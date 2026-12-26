import AppKit
import CoreImage
import Foundation
import Vision

struct OcrLine: Codable {
    let text: String
    let confidence: Float
    let box: [Double]
}

struct ImageResult: Codable {
    let path: String
    let width: Int
    let height: Int
    let method: String
    let box: [Double]
    let maskPath: String?
    let maskArea: Double
    let instanceCount: Int
    let ocr: [OcrLine]
    let ms: Double
    let error: String?
}

func loadCGImage(path: String) -> (CGImage, Int, Int)? {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        return nil
    }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: 1600,
    ]
    guard let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
        return nil
    }
    return (cg, cg.width, cg.height)
}

func writeGrayPNG(buffer: CVPixelBuffer, width: Int, height: Int, to url: URL) -> Bool {
    let ci = CIImage(cvPixelBuffer: buffer)
    let sx = CGFloat(width) / ci.extent.width
    let sy = CGFloat(height) / ci.extent.height
    let scaled = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
    let context = CIContext(options: nil)
    guard let cs = CGColorSpace(name: CGColorSpace.linearGray),
          let cg = context.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: width, height: height), format: .L8, colorSpace: cs)
    else {
        return false
    }
    let rep = NSBitmapImageRep(cgImage: cg)
    guard let data = rep.representation(using: .png, properties: [:]) else {
        return false
    }
    do {
        try data.write(to: url)
        return true
    } catch {
        return false
    }
}

func bboxAndArea(buffer: CVPixelBuffer) -> ([Double], Double) {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let w = CVPixelBufferGetWidth(buffer)
    let h = CVPixelBufferGetHeight(buffer)
    let bpr = CVPixelBufferGetBytesPerRow(buffer)
    let fmt = CVPixelBufferGetPixelFormatType(buffer)
    guard let base = CVPixelBufferGetBaseAddress(buffer) else {
        return ([0.0, 0.0, 1.0, 1.0], 0.0)
    }
    var minX = w
    var minY = h
    var maxX = -1
    var maxY = -1
    var count = 0
    if fmt == kCVPixelFormatType_OneComponent32Float {
        for y in 0..<h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
            for x in 0..<w {
                if row[x] >= 0.5 {
                    count += 1
                    if x < minX { minX = x }
                    if x > maxX { maxX = x }
                    if y < minY { minY = y }
                    if y > maxY { maxY = y }
                }
            }
        }
    } else {
        for y in 0..<h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w {
                if row[x] >= 128 {
                    count += 1
                    if x < minX { minX = x }
                    if x > maxX { maxX = x }
                    if y < minY { minY = y }
                    if y > maxY { maxY = y }
                }
            }
        }
    }
    let area = Double(count) / Double(max(w * h, 1))
    if maxX < minX || maxY < minY {
        return ([0.0, 0.0, 1.0, 1.0], area)
    }
    return ([
        Double(minX) / Double(w),
        Double(minY) / Double(h),
        Double(maxX + 1) / Double(w),
        Double(maxY + 1) / Double(h),
    ], area)
}

func instanceScore(box: [Double], area: Double) -> Double {
    let cx = (box[0] + box[2]) * 0.5
    let cy = (box[1] + box[3]) * 0.5
    let dx = cx - 0.5
    let dy = cy - 0.5
    let dist = sqrt(dx * dx + dy * dy)
    let centerWeight = max(0.0, 1.0 - dist * 1.8)
    let areaWeight = min(area / 0.15, 1.0) * (area > 0.85 ? 0.35 : 1.0)
    return centerWeight * 0.75 + areaWeight * 0.25
}

func runOCR(on cg: CGImage, roi: CGRect? = nil) -> [OcrLine] {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = true
    req.minimumTextHeight = 0.008
    if let r = roi {
        req.regionOfInterest = r
    }
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    do {
        try handler.perform([req])
    } catch {
        return []
    }
    guard let obs = req.results else { return [] }
    return obs.compactMap { item in
        guard let top = item.topCandidates(1).first else { return nil }
        let b = item.boundingBox
        return OcrLine(
            text: top.string,
            confidence: top.confidence,
            box: [b.minX, 1.0 - b.maxY, b.maxX, 1.0 - b.minY]
        )
    }
}

func croppedCG(_ cg: CGImage, box: [Double], pad: Double = 0.06) -> CGImage {
    let w = Double(cg.width)
    let h = Double(cg.height)
    let bw = box[2] - box[0]
    let bh = box[3] - box[1]
    let x0 = max(0, Int(floor((box[0] - bw * pad) * w)))
    let y0 = max(0, Int(floor((box[1] - bh * pad) * h)))
    let x1 = min(cg.width, Int(ceil((box[2] + bw * pad) * w)))
    let y1 = min(cg.height, Int(ceil((box[3] + bh * pad) * h)))
    let rect = CGRect(x: x0, y: y0, width: max(1, x1 - x0), height: max(1, y1 - y0))
    return cg.cropping(to: rect) ?? cg
}

func processImage(path: String, maskDir: URL?, mode: String) -> ImageResult {
    let start = CFAbsoluteTimeGetCurrent()
    guard let (cg, width, height) = loadCGImage(path: path) else {
        return ImageResult(
            path: path, width: 0, height: 0, method: "error",
            box: [0, 0, 1, 1], maskPath: nil, maskArea: 0, instanceCount: 0,
            ocr: [], ms: (CFAbsoluteTimeGetCurrent() - start) * 1000.0,
            error: "failed to load image"
        )
    }
    var bestBox = [0.25, 0.25, 0.75, 0.75]
    var bestArea = 0.0
    var method = "fallback"
    var savedMask: String? = nil
    var instCount = 0
    if mode != "ocr-only" {
        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        let fgReq = VNGenerateForegroundInstanceMaskRequest()
        var foundFG = false
        do {
            try handler.perform([fgReq])
            if let obs = fgReq.results?.first, !obs.allInstances.isEmpty {
                let ids = obs.allInstances
                instCount = ids.count
                var bestScore = -1.0
                var bestMask: CVPixelBuffer? = nil
                if ids.count > 1 {
                    for id in ids {
                        let single = IndexSet(integer: id)
                        if let buf = try? obs.generateScaledMaskForImage(forInstances: single, from: handler) {
                            let (b, a) = bboxAndArea(buffer: buf)
                            if a >= 0.002 {
                                let sc = instanceScore(box: b, area: a)
                                if sc > bestScore {
                                    bestScore = sc
                                    bestBox = b
                                    bestArea = a
                                    bestMask = buf
                                    method = "fg_instance"
                                }
                            }
                        }
                    }
                }
                if bestMask == nil || ids.count == 1 {
                    if let buf = try? obs.generateScaledMaskForImage(forInstances: ids, from: handler) {
                        let (b, a) = bboxAndArea(buffer: buf)
                        if a >= 0.002 {
                            bestBox = b
                            bestArea = a
                            bestMask = buf
                            method = "fg_all"
                        }
                    }
                }
                if let buf = bestMask, let dir = maskDir {
                    let name = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent + ".png"
                    let outURL = dir.appendingPathComponent(name)
                    if writeGrayPNG(buffer: buf, width: width, height: height, to: outURL) {
                        savedMask = outURL.path
                    }
                }
                foundFG = bestMask != nil
            }
        } catch {
            foundFG = false
        }
        if !foundFG {
            let salReq = VNGenerateObjectnessBasedSaliencyImageRequest()
            do {
                try handler.perform([salReq])
                if let obs = salReq.results?.first, let obj = obs.salientObjects?.first {
                    let b = obj.boundingBox
                    bestBox = [b.minX, 1.0 - b.maxY, b.maxX, 1.0 - b.minY]
                    bestArea = (bestBox[2] - bestBox[0]) * (bestBox[3] - bestBox[1])
                    method = "saliency_obj"
                }
            } catch {
                method = "fallback"
            }
        }
    }
    var ocrLines: [OcrLine] = []
    if mode == "both" || mode == "ocr-only" {
        let crop = croppedCG(cg, box: bestBox, pad: 0.10)
        ocrLines = runOCR(on: crop)
        if ocrLines.isEmpty {
            ocrLines = runOCR(on: cg)
        }
    }
    let elapsed = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    return ImageResult(
        path: path, width: width, height: height, method: method,
        box: bestBox, maskPath: savedMask, maskArea: bestArea, instanceCount: instCount,
        ocr: ocrLines, ms: elapsed, error: nil
    )
}

let args = CommandLine.arguments
var maskDirPath: String? = nil
var outPath: String? = nil
var mode = "both"
var paths: [String] = []
var i = 1
while i < args.count {
    switch args[i] {
    case "--masks":
        i += 1
        maskDirPath = args[i]
    case "--out":
        i += 1
        outPath = args[i]
    case "--mode":
        i += 1
        mode = args[i]
    default:
        paths.append(args[i])
    }
    i += 1
}
let maskURL: URL? = maskDirPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
if let m = maskURL {
    try? FileManager.default.createDirectory(at: m, withIntermediateDirectories: true)
}
let results = paths.map { processImage(path: $0, maskDir: maskURL, mode: mode) }
let encoder = JSONEncoder()
let data = try encoder.encode(results)
if let out = outPath {
    try data.write(to: URL(fileURLWithPath: out))
} else if let str = String(data: data, encoding: .utf8) {
    print(str)
}

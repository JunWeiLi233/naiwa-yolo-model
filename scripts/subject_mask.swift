// Finds the subject of pictures with macOS 14 or newer. A person next to an animal or a thing is left out; a person alone is the subject. Lines of "picture<TAB>mask.png" on stdin; writes a grey mask (white = subject) and prints the number of subjects found. With a third column "x0,y0,x1,y1" (parts of the picture, from the top left) it takes only what is mostly inside that box, people too.
import Vision
import Foundation
import CoreImage
let ctx = CIContext()
func mean(_ im: CIImage) -> Double {
  var p: [Float] = [0, 0, 0, 0]
  ctx.render(im.applyingFilter("CIAreaAverage", parameters: ["inputExtent": CIVector(cgRect: im.extent)]), toBitmap: &p, rowBytes: 16, bounds: CGRect(x: 0, y: 0, width: 1, height: 1), format: .RGBAf, colorSpace: nil)
  return Double(p[0])
}
func inside(_ m: CVPixelBuffer, _ b: [Double]) -> (own: Double, box: Double) {  // how much of the mask is in the box, how much of the box is mask
  CVPixelBufferLockBaseAddress(m, .readOnly); defer { CVPixelBufferUnlockBaseAddress(m, .readOnly) }
  let w = CVPixelBufferGetWidth(m), h = CVPixelBufferGetHeight(m), row = CVPixelBufferGetBytesPerRow(m) / 4, v = CVPixelBufferGetBaseAddress(m)!.assumingMemoryBound(to: Float32.self); var all = 0.0, own = 0.0
  for y in stride(from: 0, to: h, by: 2) { for x in stride(from: 0, to: w, by: 2) where v[y * row + x] > 0.5 {
    all += 1; let u = Double(x) / Double(w), t = Double(y) / Double(h); if u >= b[0] && u <= b[2] && t >= b[1] && t <= b[3] { own += 1 }
  } }
  return (own / max(all, 1), 4 * own / max((b[2] - b[0]) * (b[3] - b[1]) * Double(w * h), 1))
}
while let line = readLine() {
  let p = line.components(separatedBy: "\t"); var n = 0
  if p.count == 3, let im = CIImage(contentsOf: URL(fileURLWithPath: p[0])) {
    let b = p[2].components(separatedBy: ",").compactMap { Double($0) }, r = VNGenerateForegroundInstanceMaskRequest(), h = VNImageRequestHandler(ciImage: im)
    try? h.perform([r])
    if b.count == 4, let o = r.results?.first {
      let good = o.allInstances.filter { i in guard let m = try? o.generateScaledMaskForImage(forInstances: [i], from: h) else { return false }; let (own, box) = inside(m, b); return own > 0.6 && box > 0.04 || box > 0.5 }
      if !good.isEmpty, let m = try? o.generateScaledMaskForImage(forInstances: IndexSet(good), from: h) { n = good.count; try? ctx.writePNGRepresentation(of: CIImage(cvPixelBuffer: m), to: URL(fileURLWithPath: p[1]), format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!) }
    }
  } else if p.count == 2, let im = CIImage(contentsOf: URL(fileURLWithPath: p[0])) {
    let r = VNGenerateForegroundInstanceMaskRequest(), h = VNImageRequestHandler(ciImage: im)
    try? h.perform([r])
    if let o = r.results?.first, let m = try? o.generateScaledMaskForImage(forInstances: o.allInstances, from: h) {
      n = o.allInstances.count
      var subject = CIImage(cvPixelBuffer: m)
      let who = VNGeneratePersonSegmentationRequest(); who.qualityLevel = .accurate; who.outputPixelFormat = kCVPixelFormatType_OneComponent8
      let bodies = VNDetectHumanRectanglesRequest(); bodies.upperBodyOnly = false
      try? h.perform([who, bodies])
      if (bodies.results?.count ?? 0) > 0, let b = who.results?.first?.pixelBuffer {
        var person = CIImage(cvPixelBuffer: b); person = person.transformed(by: CGAffineTransform(scaleX: subject.extent.width / person.extent.width, y: subject.extent.height / person.extent.height))
        let gone = person.applyingFilter("CIMorphologyMaximum", parameters: ["inputRadius": subject.extent.width / 150]).applyingFilter("CIColorInvert").cropped(to: subject.extent)
        let grey = subject.applyingFilter("CIColorMatrix", parameters: ["inputGVector": CIVector(x: 1, y: 0, z: 0, w: 0), "inputBVector": CIVector(x: 1, y: 0, z: 0, w: 0)])
        let rest = gone.applyingFilter("CIColorMatrix", parameters: ["inputGVector": CIVector(x: 1, y: 0, z: 0, w: 0), "inputBVector": CIVector(x: 1, y: 0, z: 0, w: 0)]).applyingFilter("CIMultiplyCompositing", parameters: ["inputBackgroundImage": grey]).cropped(to: subject.extent)
        if mean(rest) > 0.3 * mean(subject) { subject = rest }
      }
      try? ctx.writePNGRepresentation(of: subject, to: URL(fileURLWithPath: p[1]), format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!)
    }
  }
  print(n); fflush(stdout)
}

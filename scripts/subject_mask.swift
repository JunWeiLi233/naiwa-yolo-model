// Finds the subject of pictures with macOS 14 or newer. A person next to an animal or a thing is left out; a person alone is the subject. Lines of "picture<TAB>mask.png" on stdin; writes a grey mask (white = subject) and prints the number of subjects found.
import Vision
import Foundation
import CoreImage
let ctx = CIContext()
func mean(_ im: CIImage) -> Double {
  var p: [Float] = [0, 0, 0, 0]
  ctx.render(im.applyingFilter("CIAreaAverage", parameters: ["inputExtent": CIVector(cgRect: im.extent)]), toBitmap: &p, rowBytes: 16, bounds: CGRect(x: 0, y: 0, width: 1, height: 1), format: .RGBAf, colorSpace: nil)
  return Double(p[0])
}
while let line = readLine() {
  let p = line.components(separatedBy: "\t"); var n = 0
  if p.count == 2, let im = CIImage(contentsOf: URL(fileURLWithPath: p[0])) {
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

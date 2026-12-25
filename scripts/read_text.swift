// Reads the text in pictures with macOS. Picture paths on stdin; prints one line of JSON each: [[text, confidence, x, y, width, height], ...], 0..1 from the top left.
import Vision
import Foundation
import ImageIO
while let p = readLine() {
  var out: [[Any]] = []
  if let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil), let im = CGImageSourceCreateImageAtIndex(s, 0, nil) {
    let r = VNRecognizeTextRequest(); r.recognitionLevel = .accurate; r.recognitionLanguages = ["zh-Hans", "en-US"]; r.usesLanguageCorrection = false; r.minimumTextHeight = 0.02
    try? VNImageRequestHandler(cgImage: im).perform([r])
    for o in r.results ?? [] { let c = o.topCandidates(1)[0], b = o.boundingBox; out.append([c.string, Double(c.confidence), b.minX, 1 - b.maxY, b.width, b.height]) }
  }
  print(String(data: try! JSONSerialization.data(withJSONObject: out), encoding: .utf8)!); fflush(stdout)
}

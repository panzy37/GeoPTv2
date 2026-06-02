import { C, addBox, addSmallLabel, addTitle, connect, footer, setBackground } from "./theme.mjs";

export async function slide01(presentation, ctx) {
  const slide = presentation.slides.add();
  setBackground(slide);

  addTitle(
    slide,
    ctx,
    "GeoPT Baseline Architecture",
    "Layer 1-8 is intentionally collapsed into one editable backbone block."
  );

  const backbone = addBox(slide, ctx, {
    x: 360,
    y: 150,
    w: 560,
    h: 300,
    text: "GeoPT / Transolver Backbone\nLayers 1-8",
    fill: C.blueLight,
    stroke: C.blue,
    color: C.ink,
    fontSize: 30,
    bold: true,
    lineWidth: 2,
  });

  const head = addBox(slide, ctx, {
    x: 465,
    y: 505,
    w: 350,
    h: 54,
    text: "Task Regression Head",
    fill: C.white,
    stroke: C.line,
    fontSize: 18,
    bold: true,
  });

  const prediction = addBox(slide, ctx, {
    x: 465,
    y: 604,
    w: 350,
    h: 44,
    text: "Prediction and Relative L2 Error",
    fill: C.greenLight,
    stroke: C.green,
    color: C.ink,
    fontSize: 16,
    bold: true,
  });

  connect(slide, backbone, head, { fromSide: "bottom", toSide: "top", color: C.line, width: 2.4 });
  connect(slide, head, prediction, { fromSide: "bottom", toSide: "top", color: C.line, width: 2.4 });

  const baseline = addBox(slide, ctx, {
    x: 82,
    y: 245,
    w: 190,
    h: 105,
    text: "Baseline fine-tuning\n\nNo spectral branch\nNo gated fusion",
    fill: C.white,
    stroke: C.faint,
    color: C.muted,
    fontSize: 14,
    align: "center",
  });

  connect(slide, baseline, backbone, {
    fromSide: "right",
    toSide: "left",
    kind: "elbow",
    color: "#94A3B8",
    width: 1.7,
    head: false,
  });

  addSmallLabel(slide, ctx, {
    x: 940,
    y: 250,
    w: 210,
    h: 92,
    text: "Use this slide as the simple paper-method comparison: backbone only.",
    fill: C.white,
    line: { fill: C.faint, width: 1 },
    color: C.muted,
    align: "left",
    insets: { left: 12, right: 12, top: 10, bottom: 10 },
  });

  footer(slide, ctx, "Editable PPT shape diagram. Layer details are expanded on Slide 3.");
  return slide;
}

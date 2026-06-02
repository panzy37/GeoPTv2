import { C, addBox, addPlus, addSmallLabel, addTitle, connect, footer, setBackground } from "./theme.mjs";

export async function slide03(presentation, ctx) {
  const slide = presentation.slides.add();
  setBackground(slide);

  addTitle(
    slide,
    ctx,
    "Transolver Layer: One Block Expanded",
    "Each backbone layer is pre-normalized attention plus pre-normalized MLP, with residual additions."
  );

  const x = 490;
  const w = 300;
  const boxH = 42;

  const input = addBox(slide, ctx, {
    x,
    y: 94,
    w,
    h: boxH,
    text: "Input hidden state h_l",
    fill: C.blueLight,
    stroke: C.blue,
    fontSize: 15,
    bold: true,
  });
  const ln1 = addBox(slide, ctx, {
    x,
    y: 158,
    w,
    h: boxH,
    text: "LayerNorm 1",
    fill: C.white,
    stroke: C.faint,
    fontSize: 15,
  });
  const attn = addBox(slide, ctx, {
    x,
    y: 222,
    w,
    h: boxH,
    text: "Physics Attention",
    fill: C.tealLight,
    stroke: C.teal,
    fontSize: 15,
    bold: true,
  });
  const add1 = addPlus(slide, ctx, 619, 288, C.white, C.amber);
  const ln2 = addBox(slide, ctx, {
    x,
    y: 354,
    w,
    h: boxH,
    text: "LayerNorm 2",
    fill: C.white,
    stroke: C.faint,
    fontSize: 15,
  });
  const mlp = addBox(slide, ctx, {
    x,
    y: 418,
    w,
    h: boxH,
    text: "Feed-forward MLP",
    fill: C.violetLight,
    stroke: C.violet,
    fontSize: 15,
    bold: true,
  });
  const add2 = addPlus(slide, ctx, 619, 484, C.white, C.green);
  const output = addBox(slide, ctx, {
    x,
    y: 552,
    w,
    h: boxH,
    text: "Output hidden state h_{l+1}",
    fill: C.greenLight,
    stroke: C.green,
    fontSize: 15,
    bold: true,
  });

  connect(slide, input, ln1, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, ln1, attn, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, attn, add1, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, add1, ln2, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, ln2, mlp, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, mlp, add2, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, add2, output, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });

  connect(slide, input, add1, {
    kind: "elbow",
    fromSide: "left",
    toSide: "left",
    color: C.amber,
    width: 2.1,
  });
  connect(slide, add1, add2, {
    kind: "elbow",
    fromSide: "right",
    toSide: "right",
    color: C.green,
    width: 2.1,
  });

  addSmallLabel(slide, ctx, {
    x: 358,
    y: 286,
    w: 96,
    h: 34,
    text: "attention residual",
    color: C.amber,
  });
  addSmallLabel(slide, ctx, {
    x: 835,
    y: 397,
    w: 130,
    h: 34,
    text: "MLP residual",
    color: C.green,
  });

  addBox(slide, ctx, {
    x: 92,
    y: 150,
    w: 250,
    h: 118,
    text: "Physics Attention\n\nLearns slice-wise token mixing over irregular mesh points.",
    fill: C.white,
    stroke: C.teal,
    color: C.ink,
    fontSize: 13,
    align: "left",
  });

  addBox(slide, ctx, {
    x: 92,
    y: 338,
    w: 250,
    h: 102,
    text: "MLP Sublayer\n\nUpdates each token/channel after attention mixing.",
    fill: C.white,
    stroke: C.violet,
    color: C.ink,
    fontSize: 13,
    align: "left",
  });

  addBox(slide, ctx, {
    x: 890,
    y: 166,
    w: 280,
    h: 210,
    text: "Code structure\n\nfx = Attn(LN1(fx)) + fx\nfx = MLP(LN2(fx)) + fx\n\nFinal layer only:\nLN3 + output projection",
    fill: C.white,
    stroke: C.faint,
    color: C.ink,
    fontSize: 13,
    align: "left",
  });

  addSmallLabel(slide, ctx, {
    x: 912,
    y: 500,
    w: 234,
    h: 56,
    text: "The PatchSpectral module plugs into selected layer hidden states before continuing through later blocks.",
    fill: C.white,
    line: { fill: C.faint, width: 1 },
    color: C.muted,
    align: "left",
    insets: { left: 12, right: 12, top: 9, bottom: 9 },
  });

  footer(slide, ctx, "This slide expands the block represented as each Transolver Layer box on Slide 2.");
  return slide;
}

import { C, addBox, addSmallLabel, addTitle, connect, footer, setBackground } from "./theme.mjs";

export async function slide02(presentation, ctx) {
  const slide = presentation.slides.add();
  setBackground(slide);

  addTitle(
    slide,
    ctx,
    "PatchSpectral With Gated Fusion",
    "Frequency-domain patch information is converted back to per-point features z_i, then gated before entering the backbone."
  );

  const layers = [];
  const x = 410;
  const y0 = 104;
  const w = 260;
  const h = 42;
  const gap = 13;

  for (let i = 0; i < 8; i += 1) {
    const layerNo = i + 1;
    layers.push(
      addBox(slide, ctx, {
        x,
        y: y0 + i * (h + gap),
        w,
        h,
        text: `Transolver Layer ${layerNo}`,
        fill: layerNo === 5 || layerNo === 7 ? C.amberLight : C.white,
        stroke: layerNo === 5 || layerNo === 7 ? C.amber : C.faint,
        color: C.ink,
        fontSize: 15,
        bold: layerNo === 5 || layerNo === 7,
        lineWidth: layerNo === 5 || layerNo === 7 ? 1.8 : 1.1,
      })
    );
  }

  for (let i = 0; i < layers.length - 1; i += 1) {
    connect(slide, layers[i], layers[i + 1], {
      fromSide: "bottom",
      toSide: "top",
      color: C.line,
      width: 1.9,
    });
  }

  const head = addBox(slide, ctx, {
    x,
    y: 560,
    w,
    h: 44,
    text: "Regression Head",
    fill: C.greenLight,
    stroke: C.green,
    fontSize: 15,
    bold: true,
  });
  const loss = addBox(slide, ctx, {
    x,
    y: 628,
    w,
    h: 38,
    text: "Prediction / Loss",
    fill: C.white,
    stroke: C.faint,
    fontSize: 14,
  });
  connect(slide, layers[7], head, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });
  connect(slide, head, loss, { fromSide: "bottom", toSide: "top", color: C.line, width: 1.9 });

  addSmallLabel(slide, ctx, {
    x: 416,
    y: 90,
    w: 248,
    h: 14,
    text: "main GeoPT backbone",
    color: C.muted,
  });

  const branchX = 790;
  const branchW = 310;
  const branch = [
    addBox(slide, ctx, {
      x: branchX,
      y: 118,
      w: branchW,
      h: 46,
      text: "Condition-aligned local coordinates",
      fill: C.tealLight,
      stroke: C.teal,
      fontSize: 14,
      bold: true,
    }),
    addBox(slide, ctx, {
      x: branchX,
      y: 184,
      w: branchW,
      h: 46,
      text: "KNN local patch, K = 16",
      fill: C.white,
      stroke: C.faint,
      fontSize: 14,
    }),
    addBox(slide, ctx, {
      x: branchX,
      y: 250,
      w: branchW,
      h: 46,
      text: "DCT frequency coefficients",
      fill: C.violetLight,
      stroke: C.violet,
      fontSize: 14,
      bold: true,
    }),
    addBox(slide, ctx, {
      x: branchX,
      y: 316,
      w: branchW,
      h: 46,
      text: "Frequency adapter MLP",
      fill: C.white,
      stroke: C.faint,
      fontSize: 14,
    }),
    addBox(slide, ctx, {
      x: branchX,
      y: 382,
      w: branchW,
      h: 50,
      text: "Pool back to per-point feature z_i",
      fill: C.roseLight,
      stroke: C.rose,
      fontSize: 14,
      bold: true,
    }),
  ];

  for (let i = 0; i < branch.length - 1; i += 1) {
    connect(slide, branch[i], branch[i + 1], {
      fromSide: "bottom",
      toSide: "top",
      color: C.teal,
      width: 1.7,
    });
  }

  addSmallLabel(slide, ctx, {
    x: branchX,
    y: 90,
    w: branchW,
    h: 14,
    text: "PatchSpectral branch",
    color: C.teal,
  });

  const gate5 = addBox(slide, ctx, {
    x: 695,
    y: 315,
    w: 80,
    h: 48,
    text: "Gate\nLayer 5",
    fill: C.amberLight,
    stroke: C.amber,
    color: C.ink,
    fontSize: 12,
    bold: true,
  });
  const gate7 = addBox(slide, ctx, {
    x: 695,
    y: 425,
    w: 80,
    h: 48,
    text: "Gate\nLayer 7",
    fill: C.amberLight,
    stroke: C.amber,
    color: C.ink,
    fontSize: 12,
    bold: true,
  });

  connect(slide, branch[4], gate5, {
    kind: "straight",
    fromSide: "left",
    toSide: "right",
    color: C.rose,
    width: 1.9,
  });
  connect(slide, branch[4], gate7, {
    kind: "straight",
    fromSide: "left",
    toSide: "right",
    color: C.rose,
    width: 1.9,
  });
  connect(slide, gate5, layers[4], {
    fromSide: "left",
    toSide: "right",
    color: C.amber,
    width: 2.2,
  });
  connect(slide, gate7, layers[6], {
    fromSide: "left",
    toSide: "right",
    color: C.amber,
    width: 2.2,
  });

  addSmallLabel(slide, ctx, {
    x: 765,
    y: 498,
    w: 360,
    h: 62,
    text: "Fusion rule: h = h + g * delta([h, z_i])\nwhere g is learned by the gate module.",
    fill: C.white,
    line: { fill: C.faint, width: 1 },
    color: C.muted,
    align: "left",
    insets: { left: 12, right: 12, top: 9, bottom: 9 },
  });

  footer(
    slide,
    ctx,
    "The current AirCraft gated setup uses code indices 4 and 6, shown here as human Layer 5 and Layer 7."
  );
  return slide;
}

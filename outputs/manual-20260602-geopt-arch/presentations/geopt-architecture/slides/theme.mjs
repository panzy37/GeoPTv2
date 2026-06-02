export const C = {
  bg: "#F7F8FB",
  ink: "#111827",
  muted: "#5B6472",
  line: "#45515F",
  faint: "#D8DEE7",
  blue: "#2563EB",
  blueLight: "#EAF1FF",
  teal: "#0F766E",
  tealLight: "#E6F6F4",
  amber: "#B45309",
  amberLight: "#FFF4DE",
  rose: "#BE123C",
  roseLight: "#FFE8EF",
  violet: "#6D28D9",
  violetLight: "#F0E8FF",
  green: "#15803D",
  greenLight: "#E9F7EE",
  white: "#FFFFFF",
};

export function setBackground(slide) {
  slide.background.fill = C.bg;
}

export function addTitle(slide, ctx, title, subtitle) {
  ctx.addText(slide, {
    x: 52,
    y: 28,
    w: 880,
    h: 32,
    text: title,
    fontSize: 25,
    bold: true,
    color: C.ink,
    typeface: ctx.fonts.title,
  });
  if (subtitle) {
    ctx.addText(slide, {
      x: 52,
      y: 62,
      w: 1040,
      h: 26,
      text: subtitle,
      fontSize: 13,
      color: C.muted,
    });
  }
}

export function addBox(slide, ctx, opts) {
  const {
    text,
    x,
    y,
    w,
    h,
    fill = C.white,
    stroke = C.faint,
    color = C.ink,
    fontSize = 15,
    bold = false,
    align = "center",
    valign = "middle",
    radius = true,
    lineWidth = 1.2,
    name,
  } = opts;
  const shape = ctx.addShape(slide, {
    x,
    y,
    w,
    h,
    name,
    geometry: radius ? "roundRect" : "rect",
    fill,
    line: { fill: stroke, width: lineWidth, style: "solid" },
  });
  shape.text = text;
  shape.text.fontSize = fontSize;
  shape.text.color = color;
  shape.text.bold = bold;
  shape.text.typeface = ctx.fonts.body;
  shape.text.alignment = align;
  shape.text.verticalAlignment = valign;
  shape.text.insets = { left: 10, right: 10, top: 6, bottom: 6 };
  return shape;
}

export function addSmallLabel(slide, ctx, opts) {
  return ctx.addText(slide, {
    fontSize: 11,
    color: C.muted,
    align: "center",
    valign: "middle",
    insets: { left: 2, right: 2, top: 2, bottom: 2 },
    ...opts,
  });
}

export function connect(slide, from, to, opts = {}) {
  return slide.shapes.connect(from, to, {
    kind: opts.kind || "straight",
    fromSide: opts.fromSide,
    toSide: opts.toSide,
    line: {
      fill: opts.color || C.line,
      width: opts.width || 2,
      style: opts.style || "solid",
    },
    head: opts.head === false ? undefined : "triangle",
  });
}

export function addPlus(slide, ctx, x, y, fill = C.white, stroke = C.line) {
  const shape = ctx.addShape(slide, {
    x,
    y,
    w: 42,
    h: 42,
    geometry: "ellipse",
    fill,
    line: { fill: stroke, width: 1.8, style: "solid" },
  });
  shape.text = "+";
  shape.text.fontSize = 24;
  shape.text.bold = true;
  shape.text.color = stroke;
  shape.text.typeface = ctx.fonts.body;
  shape.text.alignment = "center";
  shape.text.verticalAlignment = "middle";
  shape.text.insets = { left: 0, right: 0, top: 0, bottom: 2 };
  return shape;
}

export function footer(slide, ctx, text) {
  ctx.addText(slide, {
    x: 52,
    y: 684,
    w: 1080,
    h: 18,
    text,
    fontSize: 10,
    color: "#7A8494",
  });
}

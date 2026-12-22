//! Procedural vector chess piece renderer with five distinct sets:
//! `Staunton`, `Neo`, `Woodcut`, `Glass`, and `Merida`.

use egui::{Color32, CornerRadius, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};

use crate::chess::bitboard::{Color, Piece, PieceKind};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PieceStyle {
    Staunton,
    Neo,
    Woodcut,
    Glass,
    Merida,
}

impl PieceStyle {
    pub const ALL: [PieceStyle; 5] = [
        PieceStyle::Staunton,
        PieceStyle::Neo,
        PieceStyle::Woodcut,
        PieceStyle::Glass,
        PieceStyle::Merida,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            PieceStyle::Staunton => "Staunton",
            PieceStyle::Neo => "Neo",
            PieceStyle::Woodcut => "Woodcut",
            PieceStyle::Glass => "Glass",
            PieceStyle::Merida => "Merida",
        }
    }
}

#[derive(Copy, Clone)]
struct PiecePalette {
    fill: Color32,
    outline: Color32,
    detail: Color32,
    highlight: Color32,
    facet: Color32,
    stroke_scale: f32,
}

fn mul_alpha(c: Color32, alpha: f32) -> Color32 {
    if alpha >= 0.999 {
        c
    } else {
        Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (c.a() as f32 * alpha) as u8)
    }
}

fn style_palette(color: Color, style: PieceStyle, alpha: f32) -> PiecePalette {
    let (fill, outline, detail, highlight, facet, stroke_scale) = match (style, color) {
        (PieceStyle::Staunton, Color::White) => (
            Color32::from_rgb(0xFA, 0xF6, 0xEE),
            Color32::from_rgb(0x1E, 0x1D, 0x1A),
            Color32::from_rgb(0x40, 0x3B, 0x33),
            Color32::from_rgb(0xFF, 0xFE, 0xFA),
            Color32::from_rgba_unmultiplied(0xD8, 0xCF, 0xBE, 70),
            1.0,
        ),
        (PieceStyle::Staunton, Color::Black) => (
            Color32::from_rgb(0x23, 0x22, 0x26),
            Color32::from_rgb(0x0D, 0x0D, 0x10),
            Color32::from_rgb(0xD8, 0xD1, 0xC1),
            Color32::from_rgb(0x44, 0x42, 0x4A),
            Color32::from_rgba_unmultiplied(0x52, 0x50, 0x5A, 70),
            1.0,
        ),
        (PieceStyle::Neo, Color::White) => (
            Color32::from_rgb(0xFF, 0xFF, 0xFF),
            Color32::from_rgb(0x31, 0x39, 0x45),
            Color32::from_rgb(0x52, 0x5E, 0x6E),
            Color32::from_rgb(0xF1, 0xF5, 0xF9),
            Color32::from_rgba_unmultiplied(0xE2, 0xE8, 0xF0, 110),
            0.88,
        ),
        (PieceStyle::Neo, Color::Black) => (
            Color32::from_rgb(0x27, 0x2D, 0x36),
            Color32::from_rgb(0x11, 0x15, 0x1B),
            Color32::from_rgb(0xC9, 0xD3, 0xDF),
            Color32::from_rgb(0x43, 0x4D, 0x5C),
            Color32::from_rgba_unmultiplied(0x4B, 0x56, 0x66, 95),
            0.88,
        ),
        (PieceStyle::Woodcut, Color::White) => (
            Color32::from_rgb(0xF3, 0xDF, 0xC1),
            Color32::from_rgb(0x24, 0x13, 0x09),
            Color32::from_rgb(0x61, 0x3B, 0x22),
            Color32::from_rgb(0xFC, 0xEF, 0xDA),
            Color32::from_rgba_unmultiplied(0xB8, 0x89, 0x5A, 95),
            1.08,
        ),
        (PieceStyle::Woodcut, Color::Black) => (
            Color32::from_rgb(0x42, 0x28, 0x17),
            Color32::from_rgb(0x24, 0x13, 0x09),
            Color32::from_rgb(0xD9, 0xB8, 0x94),
            Color32::from_rgb(0x6B, 0x44, 0x2A),
            Color32::from_rgba_unmultiplied(0x7C, 0x52, 0x34, 92),
            1.08,
        ),
        (PieceStyle::Glass, Color::White) => (
            Color32::from_rgb(0xEE, 0xF4, 0xFA),
            Color32::from_rgb(0x3B, 0x4F, 0x63),
            Color32::from_rgb(0x6B, 0x84, 0x9E),
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 210),
            Color32::from_rgba_unmultiplied(0xB6, 0xCE, 0xE6, 105),
            0.78,
        ),
        (PieceStyle::Glass, Color::Black) => (
            Color32::from_rgb(0x2A, 0x32, 0x3D),
            Color32::from_rgb(0x13, 0x19, 0x21),
            Color32::from_rgb(0xBA, 0xCC, 0xDE),
            Color32::from_rgba_unmultiplied(0xB8, 0xCB, 0xE0, 125),
            Color32::from_rgba_unmultiplied(0x5B, 0x6E, 0x84, 95),
            0.78,
        ),
        (PieceStyle::Merida, Color::White) => (
            Color32::from_rgb(0xF7, 0xF5, 0xF0),
            Color32::from_rgb(0x14, 0x14, 0x16),
            Color32::from_rgb(0x14, 0x14, 0x16),
            Color32::from_rgb(0xFF, 0xFF, 0xFF),
            Color32::from_rgba_unmultiplied(0xE0, 0xDC, 0xD2, 85),
            1.30,
        ),
        (PieceStyle::Merida, Color::Black) => (
            Color32::from_rgb(0x14, 0x14, 0x16),
            Color32::from_rgb(0x09, 0x09, 0x0B),
            Color32::from_rgb(0xF0, 0xED, 0xE6),
            Color32::from_rgb(0x30, 0x30, 0x36),
            Color32::from_rgba_unmultiplied(0x36, 0x36, 0x3D, 90),
            1.30,
        ),
    };
    PiecePalette {
        fill: mul_alpha(fill, alpha),
        outline: mul_alpha(outline, alpha),
        detail: mul_alpha(detail, alpha),
        highlight: mul_alpha(highlight, alpha),
        facet: mul_alpha(facet, alpha),
        stroke_scale,
    }
}

/// Renders a procedural vector chess piece inside `rect`.
/// Pass `draw_shadow = true` only for elevated floating drag ghosts.
pub fn draw_piece(painter: &Painter, rect: Rect, piece: Piece, style: PieceStyle, draw_shadow: bool) {
    draw_piece_alpha(painter, rect, piece, style, draw_shadow, 1.0);
}

/// Renders a procedural vector chess piece with uniform opacity `alpha` in `[0.0, 1.0]`.
pub fn draw_piece_alpha(
    painter: &Painter,
    rect: Rect,
    piece: Piece,
    style: PieceStyle,
    draw_shadow: bool,
    alpha: f32,
) {
    let size = rect.width().min(rect.height());
    let origin = rect.center() - Vec2::splat(size * 0.5);
    let p = |x: f32, y: f32| -> Pos2 { Pos2::new(origin.x + x * size, origin.y + y * size) };
    let r_scale = |val: f32| -> f32 { val * size };

    let pal = style_palette(piece.color, style, alpha);
    let stroke_w = (size * 0.032 * pal.stroke_scale).clamp(0.95, 3.4);
    let detail_w = (size * 0.021 * pal.stroke_scale.sqrt()).clamp(0.8, 2.0);
    let out_stroke = Stroke::new(stroke_w, pal.outline);
    let det_stroke = Stroke::new(detail_w, pal.detail);

    // Elevation oval strictly for floating drag ghosts.
    if draw_shadow {
        let shadow_col = Color32::from_black_alpha((44.0 * alpha) as u8);
        let shadow_rect =
            Rect::from_center_size(p(0.50, 0.90), Vec2::new(size * 0.62, size * 0.11));
        painter.rect_filled(
            shadow_rect,
            CornerRadius::same((size * 0.055) as u8),
            shadow_col,
        );
    }

    match style {
        PieceStyle::Staunton => {
            draw_staunton(painter, &p, r_scale, size, piece.kind, pal, out_stroke, det_stroke);
        }
        PieceStyle::Neo => {
            draw_neo(painter, &p, r_scale, size, piece.kind, pal, out_stroke, det_stroke);
        }
        PieceStyle::Woodcut => {
            draw_woodcut(painter, &p, r_scale, size, piece.kind, pal, out_stroke, det_stroke);
        }
        PieceStyle::Glass => {
            draw_glass(painter, &p, r_scale, size, piece.kind, pal, out_stroke, det_stroke);
        }
        PieceStyle::Merida => {
            draw_merida(painter, &p, r_scale, size, piece.kind, pal, out_stroke, det_stroke);
        }
    }
}

#[cfg(test)]
fn assert_convex(v: &[(f32, f32)]) {
    assert!(v.len() >= 3);
    let mut sign = 0.0;
    for i in 0..v.len() {
        let (x, y) = v[i];
        let (a, b) = v[(i + 1) % v.len()];
        for &(c, d) in v {
            if (x, y) == (c, d) || (a, b) == (c, d) {
                continue;
            }
            let cross = (a - x) * (d - y) - (b - y) * (c - x);
            assert!(cross.abs() > 1e-7 && sign * cross >= 0.0, "{v:?}");
            sign = cross;
        }
    }
}

// Share vertices across convex faces and stroke only the outside contour.
fn knight_body(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    pts: &[(f32, f32)],
    faces: &[&[u32]],
    col: Color32,
    st: Stroke,
) {
    let mut mesh = egui::Mesh::default();
    for &(x, y) in pts {
        mesh.colored_vertex(p(x, y), col);
    }
    for face in faces {
        #[cfg(test)]
        assert_convex(&face.iter().map(|&i| pts[i as usize]).collect::<Vec<_>>());
        for edge in face[1..].windows(2) {
            mesh.add_triangle(face[0], edge[0], edge[1]);
        }
    }
    painter.add(Shape::mesh(mesh));
    if !st.is_empty() {
        painter.add(Shape::closed_line(
            pts.iter().map(|&(x, y)| p(x, y)).collect(),
            st,
        ));
    }
}

fn fill_poly(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    pts: &[(f32, f32)],
    col: Color32,
    st: Stroke,
) {
    let v: Vec<Pos2> = pts.iter().map(|&(x, y)| p(x, y)).collect();
    #[cfg(test)]
    assert_convex(pts);
    painter.add(Shape::convex_polygon(v, col, st));
}

// 1. Staunton: classic tournament proportions with stepped collars and engraved detail.
#[allow(clippy::too_many_arguments)]
fn draw_staunton(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    r_scale: impl Fn(f32) -> f32,
    size: f32,
    kind: PieceKind,
    pal: PiecePalette,
    out_stroke: Stroke,
    det_stroke: Stroke,
) {
    let draw_pedestal = |top_w: f32, bot_w: f32, y_top: f32, y_bot: f32| {
        let half_t = top_w * 0.5;
        let half_b = bot_w * 0.5;
        let base_rect = Rect::from_min_max(p(0.5 - half_b, y_bot - 0.068), p(0.5 + half_b, y_bot));
        painter.rect(
            base_rect,
            CornerRadius::same((size * 0.04).max(1.0) as u8),
            pal.fill,
            out_stroke,
            StrokeKind::Middle,
        );
        fill_poly(
            painter,
            p,
            &[
                (0.5 - half_t, y_top),
                (0.5 + half_t, y_top),
                (0.5 + half_b * 0.90, y_bot - 0.062),
                (0.5 - half_b * 0.90, y_bot - 0.062),
            ],
            pal.fill,
            out_stroke,
        );
        painter.line_segment(
            [
                p(0.5 - half_b * 0.78, y_bot - 0.036),
                p(0.5 + half_b * 0.78, y_bot - 0.036),
            ],
            det_stroke,
        );
    };

    match kind {
        PieceKind::Pawn => {
            draw_pedestal(0.32, 0.58, 0.72, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.41, 0.45), (0.59, 0.45), (0.66, 0.73), (0.34, 0.73)],
                pal.fill,
                out_stroke,
            );
            let collar = Rect::from_center_size(p(0.50, 0.445), Vec2::new(size * 0.29, size * 0.062));
            painter.rect(
                collar,
                CornerRadius::same((size * 0.03).max(1.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            painter.circle(p(0.50, 0.305), r_scale(0.145), pal.fill, out_stroke);
            painter.circle_filled(p(0.455, 0.265), r_scale(0.034), pal.highlight);
        }
        PieceKind::Rook => {
            draw_pedestal(0.44, 0.66, 0.73, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.33, 0.37), (0.67, 0.37), (0.71, 0.74), (0.29, 0.74)],
                pal.fill,
                out_stroke,
            );
            let crown_base = Rect::from_min_max(p(0.25, 0.29), p(0.75, 0.385));
            painter.rect(
                crown_base,
                CornerRadius::same((size * 0.025).max(1.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            for &(x0, x1) in &[(0.25, 0.375), (0.435, 0.565), (0.625, 0.75)] {
                let merlon = Rect::from_min_max(p(x0, 0.165), p(x1, 0.305));
                painter.rect(
                    merlon,
                    CornerRadius::same((size * 0.018).max(1.0) as u8),
                    pal.fill,
                    out_stroke,
                    StrokeKind::Middle,
                );
            }
            painter.line_segment([p(0.33, 0.42), p(0.67, 0.42)], det_stroke);
            painter.line_segment([p(0.31, 0.69), p(0.69, 0.69)], det_stroke);
        }
        PieceKind::Knight => {
            draw_pedestal(0.46, 0.66, 0.74, 0.88);
            fill_poly(
                painter,
                p,
                &[
                    (0.32, 0.75),
                    (0.36, 0.49),
                    (0.55, 0.43),
                    (0.74, 0.50),
                    (0.71, 0.75),
                ],
                pal.fill,
                Stroke::NONE,
            );
            knight_body(
                painter,
                p,
                &[
                    (0.37, 0.52),
                    (0.43, 0.25),
                    (0.57, 0.19),
                    (0.70, 0.28),
                    (0.75, 0.52),
                    (0.54, 0.50),
                ],
                &[&[5, 0, 1, 2], &[2, 3, 4, 5]],
                pal.fill,
                Stroke::NONE,
            );
            fill_poly(
                painter,
                p,
                &[
                    (0.22, 0.49),
                    (0.27, 0.38),
                    (0.44, 0.23),
                    (0.56, 0.28),
                    (0.47, 0.46),
                    (0.29, 0.55),
                ],
                pal.fill,
                Stroke::NONE,
            );
            fill_poly(
                painter,
                p,
                &[(0.28, 0.54), (0.42, 0.44), (0.47, 0.50), (0.35, 0.56)],
                pal.fill,
                Stroke::NONE,
            );
            fill_poly(
                painter,
                p,
                &[(0.43, 0.25), (0.47, 0.13), (0.55, 0.21)],
                pal.fill,
                out_stroke,
            );
            let contour: Vec<Pos2> = [
                (0.32, 0.75),
                (0.37, 0.60),
                (0.43, 0.51),
                (0.33, 0.55),
                (0.24, 0.52),
                (0.22, 0.46),
                (0.29, 0.37),
                (0.42, 0.24),
                (0.47, 0.13),
                (0.55, 0.20),
                (0.65, 0.24),
                (0.72, 0.35),
                (0.75, 0.52),
                (0.71, 0.75),
            ]
            .iter()
            .map(|&(x, y)| p(x, y))
            .collect();
            painter.add(Shape::closed_line(contour, out_stroke));
            let mane: Vec<Pos2> = [(0.58, 0.26), (0.65, 0.36), (0.67, 0.50), (0.64, 0.68)]
                .iter()
                .map(|&(x, y)| p(x, y))
                .collect();
            painter.add(Shape::line(mane, det_stroke));
            painter.circle_filled(p(0.42, 0.34), r_scale(0.031), pal.detail);
            painter.circle_filled(p(0.28, 0.48), r_scale(0.019), pal.detail);
        }
        PieceKind::Bishop => {
            draw_pedestal(0.40, 0.64, 0.74, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.40, 0.53), (0.60, 0.53), (0.67, 0.75), (0.33, 0.75)],
                pal.fill,
                out_stroke,
            );
            let collar = Rect::from_center_size(p(0.50, 0.53), Vec2::new(size * 0.32, size * 0.06));
            painter.rect(
                collar,
                CornerRadius::same((size * 0.03).max(1.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            fill_poly(
                painter,
                p,
                &[
                    (0.36, 0.49),
                    (0.34, 0.37),
                    (0.43, 0.24),
                    (0.50, 0.20),
                    (0.57, 0.24),
                    (0.66, 0.37),
                    (0.64, 0.49),
                ],
                pal.fill,
                out_stroke,
            );
            painter.circle(p(0.50, 0.155), r_scale(0.052), pal.fill, out_stroke);
            painter.line_segment([p(0.51, 0.34), p(0.62, 0.25)], out_stroke);
            painter.line_segment([p(0.45, 0.37), p(0.55, 0.37)], det_stroke);
            painter.line_segment([p(0.50, 0.32), p(0.50, 0.43)], det_stroke);
        }
        PieceKind::Queen => {
            draw_pedestal(0.46, 0.68, 0.74, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.32, 0.57), (0.68, 0.57), (0.72, 0.75), (0.28, 0.75)],
                pal.fill,
                out_stroke,
            );
            for &(lx, rx, tip_x, tip_y) in &[
                (0.28, 0.38, 0.17, 0.30),
                (0.35, 0.46, 0.32, 0.22),
                (0.44, 0.56, 0.50, 0.18),
                (0.54, 0.65, 0.68, 0.22),
                (0.62, 0.72, 0.83, 0.30),
            ] {
                fill_poly(painter, p, &[(lx, 0.58), (tip_x, tip_y), (rx, 0.58)], pal.fill, out_stroke);
                painter.circle(p(tip_x, tip_y), r_scale(0.044), pal.fill, out_stroke);
            }
            let band = Rect::from_center_size(p(0.50, 0.585), Vec2::new(size * 0.44, size * 0.085));
            painter.rect(
                band,
                CornerRadius::same((size * 0.035).max(1.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            for &jx in &[0.38, 0.50, 0.62] {
                painter.circle_filled(p(jx, 0.585), r_scale(0.020), pal.detail);
            }
        }
        PieceKind::King => {
            draw_pedestal(0.46, 0.68, 0.74, 0.88);
            let cross_v = Rect::from_center_size(p(0.50, 0.165), Vec2::new(size * 0.072, size * 0.19));
            let cross_h = Rect::from_center_size(p(0.50, 0.145), Vec2::new(size * 0.185, size * 0.068));
            painter.rect(cross_v, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            painter.rect(cross_h, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            painter.circle(p(0.32, 0.46), r_scale(0.145), pal.fill, out_stroke);
            painter.circle(p(0.68, 0.46), r_scale(0.145), pal.fill, out_stroke);
            fill_poly(
                painter,
                p,
                &[(0.34, 0.64), (0.39, 0.30), (0.50, 0.25), (0.61, 0.30), (0.66, 0.64)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.31, 0.58), (0.69, 0.58), (0.72, 0.75), (0.28, 0.75)],
                pal.fill,
                out_stroke,
            );
            let band = Rect::from_center_size(p(0.50, 0.61), Vec2::new(size * 0.44, size * 0.075));
            painter.rect(
                band,
                CornerRadius::same((size * 0.03).max(1.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            painter.line_segment([p(0.50, 0.29), p(0.50, 0.57)], det_stroke);
            painter.line_segment([p(0.34, 0.69), p(0.66, 0.69)], det_stroke);
        }
    }
}

// 2. Neo: smooth modern rounded silhouettes with clean minimal inner lines.
#[allow(clippy::too_many_arguments)]
fn draw_neo(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    r_scale: impl Fn(f32) -> f32,
    size: f32,
    kind: PieceKind,
    pal: PiecePalette,
    out_stroke: Stroke,
    det_stroke: Stroke,
) {
    let draw_pill_base = |half_w: f32, y_bot: f32| {
        let r = Rect::from_min_max(p(0.5 - half_w, y_bot - 0.115), p(0.5 + half_w, y_bot));
        painter.rect(
            r,
            CornerRadius::same((size * 0.058).max(2.0) as u8),
            pal.fill,
            out_stroke,
            StrokeKind::Middle,
        );
    };

    match kind {
        PieceKind::Pawn => {
            draw_pill_base(0.285, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.40, 0.47), (0.60, 0.47), (0.71, 0.78), (0.29, 0.78)],
                pal.fill,
                out_stroke,
            );
            let collar = Rect::from_center_size(p(0.50, 0.49), Vec2::new(size * 0.34, size * 0.075));
            painter.rect(
                collar,
                CornerRadius::same((size * 0.038).max(2.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            painter.circle(p(0.50, 0.315), r_scale(0.165), pal.fill, out_stroke);
            painter.circle_filled(p(0.445, 0.27), r_scale(0.036), pal.highlight);
        }
        PieceKind::Rook => {
            draw_pill_base(0.32, 0.88);
            let stem = Rect::from_min_max(p(0.31, 0.37), p(0.69, 0.78));
            painter.rect(
                stem,
                CornerRadius::same((size * 0.03).max(1.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            let head = Rect::from_min_max(p(0.24, 0.20), p(0.76, 0.39));
            painter.rect(
                head,
                CornerRadius::same((size * 0.045).max(2.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
            for &nx in &[0.395, 0.605] {
                let notch = Rect::from_center_size(p(nx, 0.225), Vec2::new(size * 0.085, size * 0.085));
                painter.rect_filled(notch, CornerRadius::same(2), pal.outline);
            }
            painter.line_segment([p(0.34, 0.44), p(0.66, 0.44)], det_stroke);
        }
        PieceKind::Knight => {
            draw_pill_base(0.32, 0.88);
            knight_body(
                painter,
                p,
                &[
                    (0.28, 0.78),
                    (0.34, 0.50),
                    (0.21, 0.44),
                    (0.26, 0.32),
                    (0.46, 0.17),
                    (0.65, 0.23),
                    (0.76, 0.45),
                    (0.72, 0.78),
                ],
                &[&[1, 2, 3, 4, 5], &[1, 5, 6, 7, 0]],
                pal.fill,
                out_stroke,
            );
            painter.circle_filled(p(0.43, 0.33), r_scale(0.032), pal.detail);
            painter.line_segment([p(0.55, 0.27), p(0.67, 0.46)], det_stroke);
            painter.line_segment([p(0.67, 0.46), p(0.64, 0.70)], det_stroke);
        }
        PieceKind::Bishop => {
            draw_pill_base(0.30, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.38, 0.54), (0.62, 0.54), (0.71, 0.78), (0.29, 0.78)],
                pal.fill,
                out_stroke,
            );
            painter.circle(p(0.50, 0.365), r_scale(0.185), pal.fill, out_stroke);
            painter.circle(p(0.50, 0.155), r_scale(0.052), pal.fill, out_stroke);
            painter.line_segment([p(0.50, 0.34), p(0.63, 0.24)], out_stroke);
        }
        PieceKind::Queen => {
            draw_pill_base(0.33, 0.88);
            fill_poly(
                painter,
                p,
                &[(0.28, 0.52), (0.72, 0.52), (0.70, 0.78), (0.30, 0.78)],
                pal.fill,
                out_stroke,
            );
            for &(cx, cy, rad) in &[(0.25, 0.34, 0.095), (0.50, 0.25, 0.105), (0.75, 0.34, 0.095)] {
                fill_poly(
                    painter,
                    p,
                    &[(cx - 0.075, 0.54), (cx, cy), (cx + 0.075, 0.54)],
                    pal.fill,
                    out_stroke,
                );
                painter.circle(p(cx, cy), r_scale(rad * 0.52), pal.fill, out_stroke);
            }
            let band = Rect::from_center_size(p(0.50, 0.56), Vec2::new(size * 0.44, size * 0.085));
            painter.rect(
                band,
                CornerRadius::same((size * 0.042).max(2.0) as u8),
                pal.fill,
                out_stroke,
                StrokeKind::Middle,
            );
        }
        PieceKind::King => {
            draw_pill_base(0.33, 0.88);
            let cv = Rect::from_center_size(p(0.50, 0.18), Vec2::new(size * 0.072, size * 0.18));
            let ch = Rect::from_center_size(p(0.50, 0.15), Vec2::new(size * 0.18, size * 0.068));
            painter.rect(cv, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            painter.rect(ch, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            painter.circle(p(0.34, 0.47), r_scale(0.165), pal.fill, out_stroke);
            painter.circle(p(0.66, 0.47), r_scale(0.165), pal.fill, out_stroke);
            fill_poly(
                painter,
                p,
                &[(0.34, 0.52), (0.50, 0.27), (0.66, 0.52), (0.69, 0.78), (0.31, 0.78)],
                pal.fill,
                out_stroke,
            );
            painter.line_segment([p(0.50, 0.34), p(0.50, 0.67)], det_stroke);
        }
    }
}

// 3. Woodcut: broad stepped rustic plinths, turning grooves, and warm wood bands.
#[allow(clippy::too_many_arguments)]
fn draw_woodcut(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    r_scale: impl Fn(f32) -> f32,
    size: f32,
    kind: PieceKind,
    pal: PiecePalette,
    out_stroke: Stroke,
    det_stroke: Stroke,
) {
    let draw_plinth = |half_w: f32| {
        let low = Rect::from_min_max(p(0.5 - half_w, 0.79), p(0.5 + half_w, 0.89));
        let mid = Rect::from_min_max(p(0.5 - half_w * 0.82, 0.72), p(0.5 + half_w * 0.82, 0.80));
        painter.rect(low, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
        painter.rect(mid, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
        painter.rect_filled(
            Rect::from_min_max(p(0.5 - half_w * 0.88, 0.825), p(0.5 + half_w * 0.88, 0.86)),
            CornerRadius::ZERO,
            pal.facet,
        );
    };

    match kind {
        PieceKind::Pawn => {
            draw_plinth(0.32);
            fill_poly(
                painter,
                p,
                &[(0.38, 0.45), (0.62, 0.45), (0.71, 0.73), (0.29, 0.73)],
                pal.fill,
                out_stroke,
            );
            painter.line_segment([p(0.35, 0.59), p(0.65, 0.59)], det_stroke);
            let ring = Rect::from_center_size(p(0.50, 0.435), Vec2::new(size * 0.35, size * 0.068));
            painter.rect(ring, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            painter.circle(p(0.50, 0.285), r_scale(0.15), pal.fill, out_stroke);
            // Lathe band across head
            painter.line_segment([p(0.38, 0.30), p(0.62, 0.30)], det_stroke);
            painter.circle_filled(p(0.45, 0.24), r_scale(0.032), pal.highlight);
        }
        PieceKind::Rook => {
            draw_plinth(0.35);
            fill_poly(
                painter,
                p,
                &[(0.31, 0.36), (0.69, 0.36), (0.73, 0.73), (0.27, 0.73)],
                pal.fill,
                out_stroke,
            );
            for &y in &[0.46, 0.56, 0.65] {
                painter.line_segment([p(0.32, y), p(0.68, y)], det_stroke);
            }
            let ledge = Rect::from_min_max(p(0.22, 0.29), p(0.78, 0.37));
            painter.rect(ledge, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            for &(x0, x1) in &[(0.22, 0.36), (0.43, 0.57), (0.64, 0.78)] {
                let m = Rect::from_min_max(p(x0, 0.15), p(x1, 0.30));
                painter.rect(m, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            }
        }
        PieceKind::Knight => {
            draw_plinth(0.35);
            knight_body(
                painter,
                p,
                &[
                    (0.28, 0.73),
                    (0.34, 0.50),
                    (0.20, 0.50),
                    (0.23, 0.38),
                    (0.40, 0.22),
                    (0.46, 0.12),
                    (0.56, 0.21),
                    (0.71, 0.32),
                    (0.76, 0.53),
                    (0.71, 0.73),
                ],
                &[&[1, 2, 3, 4], &[4, 5, 6], &[1, 4, 6], &[1, 6, 7, 8, 9, 0]],
                pal.fill,
                out_stroke,
            );
            // Wood-engraved mane ribs
            for &(y0, y1) in &[(0.31, 0.35), (0.42, 0.46), (0.53, 0.57), (0.63, 0.67)] {
                painter.line_segment([p(0.56, y0), p(0.70, y1)], det_stroke);
            }
            painter.circle_filled(p(0.41, 0.32), r_scale(0.032), pal.detail);
            painter.line_segment([p(0.24, 0.46), p(0.36, 0.42)], det_stroke);
        }
        PieceKind::Bishop => {
            draw_plinth(0.34);
            fill_poly(
                painter,
                p,
                &[(0.38, 0.52), (0.62, 0.52), (0.69, 0.73), (0.31, 0.73)],
                pal.fill,
                out_stroke,
            );
            painter.line_segment([p(0.35, 0.62), p(0.65, 0.62)], det_stroke);
            let ring = Rect::from_center_size(p(0.50, 0.51), Vec2::new(size * 0.36, size * 0.068));
            painter.rect(ring, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            fill_poly(
                painter,
                p,
                &[(0.35, 0.48), (0.33, 0.34), (0.50, 0.19), (0.67, 0.34), (0.65, 0.48)],
                pal.fill,
                out_stroke,
            );
            painter.circle(p(0.50, 0.145), r_scale(0.052), pal.fill, out_stroke);
            painter.line_segment([p(0.50, 0.36), p(0.63, 0.25)], out_stroke);
            painter.line_segment([p(0.37, 0.41), p(0.63, 0.41)], det_stroke);
        }
        PieceKind::Queen => {
            draw_plinth(0.36);
            fill_poly(
                painter,
                p,
                &[(0.29, 0.54), (0.71, 0.54), (0.74, 0.73), (0.26, 0.73)],
                pal.fill,
                out_stroke,
            );
            for &(lx, rx, tx, ty) in &[
                (0.24, 0.36, 0.16, 0.27),
                (0.34, 0.46, 0.32, 0.20),
                (0.44, 0.56, 0.50, 0.15),
                (0.54, 0.66, 0.68, 0.20),
                (0.64, 0.76, 0.84, 0.27),
            ] {
                fill_poly(painter, p, &[(lx, 0.55), (tx, ty), (rx, 0.55)], pal.fill, out_stroke);
                painter.circle(p(tx, ty), r_scale(0.041), pal.fill, out_stroke);
            }
            let band = Rect::from_center_size(p(0.50, 0.56), Vec2::new(size * 0.46, size * 0.088));
            painter.rect(band, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            painter.line_segment([p(0.31, 0.65), p(0.69, 0.65)], det_stroke);
        }
        PieceKind::King => {
            draw_plinth(0.36);
            let cv = Rect::from_center_size(p(0.50, 0.155), Vec2::new(size * 0.082, size * 0.18));
            let ch = Rect::from_center_size(p(0.50, 0.135), Vec2::new(size * 0.21, size * 0.072));
            painter.rect(cv, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            painter.rect(ch, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            fill_poly(
                painter,
                p,
                &[
                    (0.24, 0.52),
                    (0.20, 0.35),
                    (0.36, 0.27),
                    (0.50, 0.24),
                    (0.64, 0.27),
                    (0.80, 0.35),
                    (0.76, 0.52),
                    (0.71, 0.73),
                    (0.29, 0.73),
                ],
                pal.fill,
                out_stroke,
            );
            let band = Rect::from_center_size(p(0.50, 0.56), Vec2::new(size * 0.48, size * 0.078));
            painter.rect(band, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            painter.line_segment([p(0.50, 0.26), p(0.50, 0.52)], det_stroke);
            painter.line_segment([p(0.32, 0.65), p(0.68, 0.65)], det_stroke);
        }
    }
}

// 4. Glass: slender architectural silhouettes with crisp thin strokes and prism facets.
#[allow(clippy::too_many_arguments)]
fn draw_glass(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    r_scale: impl Fn(f32) -> f32,
    size: f32,
    kind: PieceKind,
    pal: PiecePalette,
    out_stroke: Stroke,
    det_stroke: Stroke,
) {
    let draw_bevel_base = |half_w: f32| {
        fill_poly(
            painter,
            p,
            &[
                (0.5 - half_w * 0.78, 0.78),
                (0.5 + half_w * 0.78, 0.78),
                (0.5 + half_w, 0.88),
                (0.5 - half_w, 0.88),
            ],
            pal.fill,
            out_stroke,
        );
        fill_poly(
            painter,
            p,
            &[
                (0.5, 0.78),
                (0.5 + half_w * 0.78, 0.78),
                (0.5 + half_w, 0.88),
                (0.5, 0.88),
            ],
            pal.facet,
            Stroke::NONE,
        );
    };
    let spec_stroke = Stroke::new((size * 0.022).max(0.9), pal.highlight);

    match kind {
        PieceKind::Pawn => {
            draw_bevel_base(0.26);
            fill_poly(
                painter,
                p,
                &[(0.43, 0.43), (0.57, 0.43), (0.66, 0.78), (0.34, 0.78)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.43), (0.57, 0.43), (0.66, 0.78), (0.50, 0.78)],
                pal.facet,
                Stroke::NONE,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.14), (0.63, 0.27), (0.50, 0.42), (0.37, 0.27)],
                pal.fill,
                out_stroke,
            );
            painter.line_segment([p(0.41, 0.27), p(0.49, 0.18)], spec_stroke);
            painter.line_segment([p(0.39, 0.74), p(0.46, 0.47)], spec_stroke);
        }
        PieceKind::Rook => {
            draw_bevel_base(0.30);
            fill_poly(
                painter,
                p,
                &[(0.34, 0.35), (0.66, 0.35), (0.69, 0.78), (0.31, 0.78)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.35), (0.66, 0.35), (0.69, 0.78), (0.50, 0.78)],
                pal.facet,
                Stroke::NONE,
            );
            fill_poly(
                painter,
                p,
                &[(0.26, 0.20), (0.74, 0.20), (0.69, 0.35), (0.31, 0.35)],
                pal.fill,
                out_stroke,
            );
            for &x in &[0.39, 0.61] {
                fill_poly(
                    painter,
                    p,
                    &[(x - 0.045, 0.20), (x + 0.045, 0.20), (x + 0.045, 0.27), (x - 0.045, 0.27)],
                    pal.outline,
                    Stroke::NONE,
                );
            }
            painter.line_segment([p(0.35, 0.72), p(0.38, 0.40)], spec_stroke);
        }
        PieceKind::Knight => {
            draw_bevel_base(0.30);
            knight_body(
                painter,
                p,
                &[
                    (0.33, 0.78),
                    (0.39, 0.48),
                    (0.22, 0.42),
                    (0.42, 0.19),
                    (0.48, 0.11),
                    (0.62, 0.21),
                    (0.74, 0.46),
                    (0.68, 0.78),
                ],
                &[&[1, 2, 3], &[3, 4, 5], &[1, 3, 5], &[1, 5, 6, 7, 0]],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.17), (0.62, 0.21), (0.74, 0.46), (0.68, 0.78), (0.50, 0.78)],
                pal.facet,
                Stroke::NONE,
            );
            painter.line_segment([p(0.27, 0.40), p(0.45, 0.22)], spec_stroke);
            painter.circle_filled(p(0.44, 0.30), r_scale(0.025), pal.detail);
        }
        PieceKind::Bishop => {
            draw_bevel_base(0.28);
            fill_poly(
                painter,
                p,
                &[(0.40, 0.50), (0.60, 0.50), (0.68, 0.78), (0.32, 0.78)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.50), (0.60, 0.50), (0.68, 0.78), (0.50, 0.78)],
                pal.facet,
                Stroke::NONE,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.15), (0.65, 0.34), (0.56, 0.50), (0.44, 0.50), (0.35, 0.34)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.15), (0.65, 0.34), (0.56, 0.50), (0.50, 0.50)],
                pal.facet,
                Stroke::NONE,
            );
            painter.circle(p(0.50, 0.115), r_scale(0.036), pal.fill, out_stroke);
            painter.line_segment([p(0.39, 0.33), p(0.48, 0.21)], spec_stroke);
            painter.line_segment([p(0.52, 0.34), p(0.62, 0.25)], det_stroke);
        }
        PieceKind::Queen => {
            draw_bevel_base(0.32);
            fill_poly(
                painter,
                p,
                &[(0.28, 0.50), (0.72, 0.50), (0.69, 0.78), (0.31, 0.78)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.50), (0.72, 0.50), (0.69, 0.78), (0.50, 0.78)],
                pal.facet,
                Stroke::NONE,
            );
            for &(lx, rx, tx, ty) in &[
                (0.24, 0.39, 0.18, 0.26),
                (0.39, 0.61, 0.50, 0.15),
                (0.61, 0.76, 0.82, 0.26),
            ] {
                fill_poly(painter, p, &[(lx, 0.50), (tx, ty), (rx, 0.50)], pal.fill, out_stroke);
                fill_poly(
                    painter,
                    p,
                    &[(tx, ty - 0.045), (tx + 0.038, ty), (tx, ty + 0.045), (tx - 0.038, ty)],
                    pal.highlight,
                    out_stroke,
                );
            }
            painter.line_segment([p(0.35, 0.73), p(0.33, 0.55)], spec_stroke);
        }
        PieceKind::King => {
            draw_bevel_base(0.32);
            fill_poly(
                painter,
                p,
                &[(0.50, 0.07), (0.54, 0.13), (0.50, 0.24), (0.46, 0.13)],
                pal.fill,
                out_stroke,
            );
            painter.line_segment([p(0.41, 0.135), p(0.59, 0.135)], out_stroke);
            fill_poly(
                painter,
                p,
                &[
                    (0.24, 0.45),
                    (0.36, 0.25),
                    (0.64, 0.25),
                    (0.76, 0.45),
                    (0.68, 0.78),
                    (0.32, 0.78),
                ],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.50, 0.25), (0.64, 0.25), (0.76, 0.45), (0.68, 0.78), (0.50, 0.78)],
                pal.facet,
                Stroke::NONE,
            );
            painter.line_segment([p(0.30, 0.44), p(0.38, 0.29)], spec_stroke);
            painter.line_segment([p(0.50, 0.28), p(0.50, 0.72)], det_stroke);
        }
    }
}

// 5. Merida: bold club silhouettes, heavier uniform outlines, high legibility.
#[allow(clippy::too_many_arguments)]
fn draw_merida(
    painter: &Painter,
    p: &dyn Fn(f32, f32) -> Pos2,
    r_scale: impl Fn(f32) -> f32,
    size: f32,
    kind: PieceKind,
    pal: PiecePalette,
    out_stroke: Stroke,
    det_stroke: Stroke,
) {
    let draw_base = |half_w: f32| {
        let r = Rect::from_min_max(p(0.5 - half_w, 0.755), p(0.5 + half_w, 0.875));
        painter.rect(
            r,
            CornerRadius::same((size * 0.04).max(1.0) as u8),
            pal.fill,
            out_stroke,
            StrokeKind::Middle,
        );
    };

    match kind {
        PieceKind::Pawn => {
            draw_base(0.31);
            fill_poly(
                painter,
                p,
                &[(0.38, 0.46), (0.62, 0.46), (0.72, 0.765), (0.28, 0.765)],
                pal.fill,
                out_stroke,
            );
            painter.circle(p(0.50, 0.295), r_scale(0.175), pal.fill, out_stroke);
        }
        PieceKind::Rook => {
            draw_base(0.34);
            let body = Rect::from_min_max(p(0.28, 0.36), p(0.72, 0.765));
            painter.rect(body, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            let top = Rect::from_min_max(p(0.20, 0.20), p(0.80, 0.365));
            painter.rect(top, CornerRadius::same(2), pal.fill, out_stroke, StrokeKind::Middle);
            for &x in &[0.37, 0.63] {
                let notch = Rect::from_center_size(p(x, 0.21), Vec2::new(size * 0.095, size * 0.10));
                painter.rect_filled(notch, CornerRadius::ZERO, pal.outline);
            }
        }
        PieceKind::Knight => {
            draw_base(0.34);
            knight_body(
                painter,
                p,
                &[
                    (0.28, 0.765),
                    (0.33, 0.50),
                    (0.19, 0.47),
                    (0.28, 0.29),
                    (0.49, 0.14),
                    (0.70, 0.25),
                    (0.77, 0.50),
                    (0.73, 0.765),
                ],
                &[&[1, 2, 3, 4, 5], &[1, 5, 6, 7, 0]],
                pal.fill,
                out_stroke,
            );
            painter.circle_filled(p(0.41, 0.32), r_scale(0.036), pal.detail);
        }
        PieceKind::Bishop => {
            draw_base(0.33);
            fill_poly(
                painter,
                p,
                &[(0.36, 0.50), (0.64, 0.50), (0.72, 0.765), (0.28, 0.765)],
                pal.fill,
                out_stroke,
            );
            fill_poly(
                painter,
                p,
                &[(0.31, 0.49), (0.36, 0.29), (0.50, 0.155), (0.64, 0.29), (0.69, 0.49)],
                pal.fill,
                out_stroke,
            );
            painter.circle(p(0.50, 0.135), r_scale(0.052), pal.fill, out_stroke);
            painter.line_segment([p(0.50, 0.35), p(0.64, 0.23)], det_stroke);
        }
        PieceKind::Queen => {
            draw_base(0.35);
            fill_poly(
                painter,
                p,
                &[(0.24, 0.45), (0.76, 0.45), (0.71, 0.765), (0.29, 0.765)],
                pal.fill,
                out_stroke,
            );
            for &(lx, rx, tx, ty) in &[
                (0.22, 0.40, 0.17, 0.23),
                (0.39, 0.61, 0.50, 0.16),
                (0.60, 0.78, 0.83, 0.23),
            ] {
                fill_poly(painter, p, &[(lx, 0.48), (tx, ty), (rx, 0.48)], pal.fill, out_stroke);
                painter.circle(p(tx, ty), r_scale(0.054), pal.fill, out_stroke);
            }
        }
        PieceKind::King => {
            draw_base(0.35);
            let cv = Rect::from_center_size(p(0.50, 0.175), Vec2::new(size * 0.092, size * 0.195));
            let ch = Rect::from_center_size(p(0.50, 0.15), Vec2::new(size * 0.22, size * 0.084));
            painter.rect(cv, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            painter.rect(ch, CornerRadius::same(1), pal.fill, out_stroke, StrokeKind::Middle);
            fill_poly(
                painter,
                p,
                &[(0.23, 0.47), (0.31, 0.27), (0.69, 0.27), (0.77, 0.47), (0.70, 0.765), (0.30, 0.765)],
                pal.fill,
                out_stroke,
            );
            painter.line_segment([p(0.50, 0.34), p(0.50, 0.67)], det_stroke);
        }
    }
}

#[test]
fn all_piece_faces_are_convex() {
    let ctx = egui::Context::default();
    let _ = ctx.run(Default::default(), |ctx| {
        let painter = ctx.layer_painter(egui::LayerId::background());
        for style in PieceStyle::ALL {
            for color in [Color::Black, Color::White] {
                for kind in [
                    PieceKind::King,
                    PieceKind::Queen,
                    PieceKind::Bishop,
                    PieceKind::Knight,
                    PieceKind::Rook,
                    PieceKind::Pawn,
                ] {
                    draw_piece(
                        &painter,
                        Rect::from_min_size(Pos2::ZERO, Vec2::splat(80.0)),
                        Piece::new(color, kind),
                        style,
                        true,
                    );
                }
            }
        }
    });
}

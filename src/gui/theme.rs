//! Light/dark UI color tokens, board theme presets, custom accent contrast,
//! and right-click board annotation colors for the desktop GUI.

use egui::{Color32, CornerRadius, Shadow, Stroke, Visuals};

pub const OBSIDIAN: Color32 = Color32::from_rgb(0x18, 0x18, 0x1B);
pub const OFF_WHITE: Color32 = Color32::from_rgb(0xFA, 0xF8, 0xF5);
pub const DARK_FLIP_ACCENT: Color32 = Color32::from_rgb(0xF4, 0xF4, 0xF5);
pub const BURNT_ORANGE: Color32 = Color32::from_rgb(0xEA, 0x64, 0x1D);
pub const EMERALD: Color32 = Color32::from_rgb(0x0F, 0x76, 0x6E);
pub const ROYAL_BLUE: Color32 = Color32::from_rgb(0x1D, 0x4E, 0xD8);
pub const AMBER: Color32 = Color32::from_rgb(0xB4, 0x53, 0x09);

pub const ACCENT_PRESETS: [(&str, Color32); 5] = [
    ("Obsidian", OBSIDIAN),
    ("Burnt Orange", BURNT_ORANGE),
    ("Emerald", EMERALD),
    ("Royal Blue", ROYAL_BLUE),
    ("Amber", AMBER),
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ThemeMode {
    Light,
    Dark,
}

impl ThemeMode {
    pub fn toggle(self) -> Self {
        match self {
            ThemeMode::Light => ThemeMode::Dark,
            ThemeMode::Dark => ThemeMode::Light,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ThemeMode::Light => "Light",
            ThemeMode::Dark => "Dark",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BoardTheme {
    WarmBeige,
    Tournament,
    SlateBlue,
    IvoryStone,
    Espresso,
}

impl BoardTheme {
    pub const ALL: [BoardTheme; 5] = [
        BoardTheme::WarmBeige,
        BoardTheme::Tournament,
        BoardTheme::SlateBlue,
        BoardTheme::IvoryStone,
        BoardTheme::Espresso,
    ];

    pub const fn swatch(self) -> (&'static str, Color32, Color32) {
        match self {
            BoardTheme::WarmBeige => (
                "Warm Beige",
                Color32::from_rgb(0xEF, 0xE6, 0xD5),
                Color32::from_rgb(0x8C, 0x73, 0x5B),
            ),
            BoardTheme::Tournament => (
                "Tournament",
                Color32::from_rgb(0xEE, 0xEE, 0xD2),
                Color32::from_rgb(0x76, 0x96, 0x56),
            ),
            BoardTheme::SlateBlue => (
                "Slate Blue",
                Color32::from_rgb(0xE2, 0xE8, 0xF0),
                Color32::from_rgb(0x64, 0x74, 0x8B),
            ),
            BoardTheme::IvoryStone => (
                "Ivory Stone",
                Color32::from_rgb(0xF4, 0xF1, 0xEA),
                Color32::from_rgb(0x52, 0x52, 0x5B),
            ),
            BoardTheme::Espresso => (
                "Espresso",
                Color32::from_rgb(0xE6, 0xD3, 0xB3),
                Color32::from_rgb(0x6B, 0x44, 0x23),
            ),
        }
    }

    pub const fn name(self) -> &'static str {
        self.swatch().0
    }

    pub const fn light(self) -> Color32 {
        self.swatch().1
    }

    pub const fn dark(self) -> Color32 {
        self.swatch().2
    }
}

/// Computes perceptual luminance in `[0.0, 1.0]`.
#[inline]
pub fn luminance(c: Color32) -> f32 {
    (0.299 * c.r() as f32 + 0.587 * c.g() as f32 + 0.114 * c.b() as f32) / 255.0
}

/// Chooses dark or light foreground text for readable contrast against `bg`.
#[inline]
pub fn contrast_fg(bg: Color32) -> Color32 {
    if luminance(bg) > 0.62 {
        OBSIDIAN
    } else {
        OFF_WHITE
    }
}

/// Swaps near-black Obsidian (`#18181B`) to crisp light (`#F4F4F5`) in dark mode and vice versa.
#[inline]
pub fn adapt_accent_for_mode(accent: Color32, mode: ThemeMode) -> Color32 {
    match mode {
        ThemeMode::Dark if luminance(accent) < 0.14 => DARK_FLIP_ACCENT,
        ThemeMode::Light if luminance(accent) > 0.90 => OBSIDIAN,
        _ => accent,
    }
}

/// Interface, board, and accent color tokens for the current frame.
#[derive(Copy, Clone, Debug)]
pub struct Palette {
    pub canvas: Color32,
    pub panel: Color32,
    pub subsurface: Color32,
    pub control_hover: Color32,
    pub border: Color32,
    pub border_strong: Color32,
    pub ink: Color32,
    pub ink_secondary: Color32,
    pub ink_muted: Color32,
    pub accent: Color32,
    pub accent_fg: Color32,
    pub accent_soft: Color32,
    pub accent_arrow: Color32,
    pub status_active: Color32,
    pub danger: Color32,
    pub amber: Color32,
    pub board_light: Color32,
    pub board_dark: Color32,
    pub board_frame: Color32,
    pub last_move_tint: Color32,
    pub selected_tint: Color32,
    pub check_tint: Color32,
    pub legal_dot: Color32,
    pub eval_white: Color32,
    pub eval_black: Color32,
}

impl Palette {
    pub fn for_settings(mode: ThemeMode, board_theme: BoardTheme, raw_accent: Color32) -> Self {
        let accent = adapt_accent_for_mode(raw_accent, mode);
        let accent_fg = contrast_fg(accent);
        let accent_soft = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 30);
        let accent_arrow =
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 190);
        let (_, board_light, board_dark) = board_theme.swatch();

        match mode {
            ThemeMode::Light => Self {
                canvas: Color32::from_rgb(0xF4, 0xF0, 0xE7),
                panel: Color32::from_rgb(0xFC, 0xFB, 0xF8),
                subsurface: Color32::from_rgb(0xED, 0xE8, 0xDC),
                control_hover: Color32::from_rgb(0xE3, 0xDD, 0xD0),
                border: Color32::from_rgb(0xD9, 0xD3, 0xC5),
                border_strong: Color32::from_rgb(0xC5, 0xBE, 0xB0),
                ink: OBSIDIAN,
                ink_secondary: Color32::from_rgb(0x57, 0x53, 0x4E),
                ink_muted: Color32::from_rgb(0x85, 0x7F, 0x75),
                accent,
                accent_fg,
                accent_soft,
                accent_arrow,
                status_active: Color32::from_rgb(0x16, 0xA3, 0x4A),
                danger: Color32::from_rgb(0xC9, 0x3B, 0x2B),
                amber: Color32::from_rgb(0xB4, 0x53, 0x09),
                board_light,
                board_dark,
                board_frame: Color32::from_rgb(0xC5, 0xBE, 0xB0),
                last_move_tint: Color32::from_rgba_unmultiplied(0xE8, 0xC0, 0x4E, 108),
                selected_tint: Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 68),
                check_tint: Color32::from_rgba_unmultiplied(0xDC, 0x26, 0x26, 155),
                legal_dot: Color32::from_rgba_unmultiplied(0x18, 0x18, 0x1B, 66),
                eval_white: Color32::from_rgb(0xF8, 0xF6, 0xF1),
                eval_black: Color32::from_rgb(0x27, 0x27, 0x2A),
            },
            ThemeMode::Dark => Self {
                canvas: Color32::from_rgb(0x0F, 0x10, 0x14),
                panel: Color32::from_rgb(0x18, 0x1A, 0x21),
                subsurface: Color32::from_rgb(0x21, 0x24, 0x2D),
                control_hover: Color32::from_rgb(0x2B, 0x2F, 0x3B),
                border: Color32::from_rgb(0x2A, 0x2E, 0x3A),
                border_strong: Color32::from_rgb(0x39, 0x3E, 0x4D),
                ink: Color32::from_rgb(0xF4, 0xF4, 0xF5),
                ink_secondary: Color32::from_rgb(0xB4, 0xB4, 0xBE),
                ink_muted: Color32::from_rgb(0x8E, 0x91, 0x9E),
                accent,
                accent_fg,
                accent_soft,
                accent_arrow,
                status_active: Color32::from_rgb(0x22, 0xC5, 0x5E),
                danger: Color32::from_rgb(0xEF, 0x44, 0x44),
                amber: Color32::from_rgb(0xF5, 0x9E, 0x0B),
                board_light,
                board_dark,
                board_frame: Color32::from_rgb(0x39, 0x3E, 0x4D),
                last_move_tint: Color32::from_rgba_unmultiplied(0xE8, 0xB9, 0x44, 96),
                selected_tint: Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 82),
                check_tint: Color32::from_rgba_unmultiplied(0xEF, 0x44, 0x44, 178),
                legal_dot: Color32::from_rgba_unmultiplied(0x0F, 0x10, 0x14, 96),
                eval_white: Color32::from_rgb(0xF0, 0xEF, 0xEB),
                eval_black: Color32::from_rgb(0x1E, 0x20, 0x28),
            },
        }
    }

    pub fn apply_to_ctx(&self, ctx: &egui::Context, mode: ThemeMode) {
        let mut visuals = match mode {
            ThemeMode::Light => Visuals::light(),
            ThemeMode::Dark => Visuals::dark(),
        };
        visuals.override_text_color = Some(self.ink);
        visuals.panel_fill = self.canvas;
        visuals.window_fill = self.panel;
        visuals.faint_bg_color = self.subsurface;
        visuals.extreme_bg_color = match mode {
            ThemeMode::Light => Color32::from_rgb(0xFF, 0xFE, 0xFB),
            ThemeMode::Dark => Color32::from_rgb(0x12, 0x13, 0x18),
        };
        visuals.window_stroke = Stroke::new(1.0_f32, self.border);
        visuals.window_corner_radius = CornerRadius::same(12);
        visuals.window_shadow = Shadow::NONE;
        visuals.popup_shadow = Shadow::NONE;

        let r = CornerRadius::same(8);
        visuals.widgets.noninteractive.bg_fill = self.panel;
        visuals.widgets.noninteractive.weak_bg_fill = self.panel;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, self.border);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, self.ink);
        visuals.widgets.noninteractive.corner_radius = r;

        visuals.widgets.inactive.bg_fill = self.subsurface;
        visuals.widgets.inactive.weak_bg_fill = self.subsurface;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, self.border);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, self.ink);
        visuals.widgets.inactive.corner_radius = r;

        visuals.widgets.hovered.bg_fill = self.control_hover;
        visuals.widgets.hovered.weak_bg_fill = self.control_hover;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, self.border_strong);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.1_f32, self.ink);
        visuals.widgets.hovered.corner_radius = r;

        visuals.widgets.active.bg_fill = self.accent;
        visuals.widgets.active.weak_bg_fill = self.accent;
        visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, self.accent);
        visuals.widgets.active.fg_stroke = Stroke::new(1.1_f32, self.accent_fg);
        visuals.widgets.active.corner_radius = r;

        visuals.widgets.open.bg_fill = self.control_hover;
        visuals.widgets.open.weak_bg_fill = self.control_hover;
        visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, self.accent);
        visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, self.ink);
        visuals.widgets.open.corner_radius = r;

        visuals.selection.bg_fill = self.accent;
        visuals.selection.stroke = Stroke::new(1.0_f32, self.accent_fg);

        let mut style = (*ctx.style()).clone();
        style.visuals = visuals;
        style.spacing.item_spacing = egui::vec2(6.0, 6.0);
        style.spacing.button_padding = egui::vec2(9.0, 5.0);
        ctx.set_style(style);
    }
}

/// Right-click board annotation colors.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnnotationColor {
    Crimson, // Default Right-Click
    Green,   // Shift + Right-Click
    Blue,    // Ctrl + Right-Click
    Ochre,   // Alt + Right-Click
}

impl AnnotationColor {
    pub fn from_modifiers(m: egui::Modifiers) -> Self {
        if m.shift {
            AnnotationColor::Green
        } else if m.ctrl || m.command {
            AnnotationColor::Blue
        } else if m.alt {
            AnnotationColor::Ochre
        } else {
            AnnotationColor::Crimson
        }
    }

    pub fn square_fill(self) -> Color32 {
        match self {
            AnnotationColor::Crimson => Color32::from_rgba_unmultiplied(0xC9, 0x45, 0x33, 140),
            AnnotationColor::Green => Color32::from_rgba_unmultiplied(0x2A, 0x7A, 0x47, 140),
            AnnotationColor::Blue => Color32::from_rgba_unmultiplied(0x2A, 0x6B, 0xA8, 140),
            AnnotationColor::Ochre => Color32::from_rgba_unmultiplied(0xD4, 0x9B, 0x27, 148),
        }
    }

    pub fn arrow_fill(self) -> Color32 {
        match self {
            AnnotationColor::Crimson => Color32::from_rgba_unmultiplied(0xC9, 0x45, 0x33, 212),
            AnnotationColor::Green => Color32::from_rgba_unmultiplied(0x2A, 0x7A, 0x47, 212),
            AnnotationColor::Blue => Color32::from_rgba_unmultiplied(0x2A, 0x6B, 0xA8, 212),
            AnnotationColor::Ochre => Color32::from_rgba_unmultiplied(0xD4, 0x9B, 0x27, 218),
        }
    }
}

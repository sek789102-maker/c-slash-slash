package dev.c2lang.app;

import android.text.Editable;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Syntax coloring for C// source (same token classes as the VS Code grammar). */
final class Highlighter {
    static final int TEXT = 0xFFCDD6F4;
    private static final int COMMENT = 0xFF7F849C;
    private static final int STRING = 0xFFA6E3A1;
    private static final int NUMBER = 0xFFFAB387;
    private static final int KEYWORD = 0xFFCBA6F7;
    private static final int TYPE = 0xFFF9E2AF;
    private static final int BUILTIN = 0xFF89B4FA;
    private static final int ATTRIBUTE = 0xFFF38BA8;

    private static final Pattern TOKENS = Pattern.compile(
            "(?<comment>//[^\\n]*|/\\*[\\s\\S]*?(\\*/|$))"
                    + "|(?<string>\"(\\\\.|[^\"\\\\\\n])*\"?)"
                    + "|(?<attr>@kernel)"
                    + "|(?<number>\\b(0x[0-9A-Fa-f_]+|0b[01_]+|[0-9][0-9_]*(\\.[0-9_]+)?([eE][+-]?[0-9]+)?)\\b)"
                    + "|(?<keyword>\\b(let|var|fn|struct|const|import|extern|inline|if|else|while|for|in|break"
                    + "|continue|return|as|true|false|mut|parallel|simd|reduce|launch|volatile)\\b)"
                    + "|(?<type>\\b(i8|i16|i32|i64|u8|u16|u32|u64|int8|f16|bf16|f32|f64|bool|str|void"
                    + "|tensor|vec|atomic|device)\\b|\\b[A-Z][A-Za-z0-9_]*\\b)"
                    + "|(?<builtin>\\b(print|sqrt|exp|log|tanh|sin|cos|round|floor|ceil|sigmoid|relu|gelu|abs"
                    + "|min|max|fma|now|threads|exit|cstr|mmio_sim|zeros|full|shape|transpose|softmax"
                    + "|layernorm|sum|save|load|vload|vstore|splat|hsum|atomic_load|atomic_store|atomic_add"
                    + "|atomic_sub|atomic_cas|device_alloc|to_device|to_host|global_id|thread_id|block_id"
                    + "|block_dim|grid_dim)\\b)");

    private Highlighter() {}

    static void apply(Editable text) {
        for (ForegroundColorSpan span : text.getSpans(0, text.length(), ForegroundColorSpan.class)) {
            text.removeSpan(span);
        }
        Matcher m = TOKENS.matcher(text);
        while (m.find()) {
            int color;
            if (m.group("comment") != null) color = COMMENT;
            else if (m.group("string") != null) color = STRING;
            else if (m.group("attr") != null) color = ATTRIBUTE;
            else if (m.group("number") != null) color = NUMBER;
            else if (m.group("keyword") != null) color = KEYWORD;
            else if (m.group("type") != null) color = TYPE;
            else color = BUILTIN;
            text.setSpan(new ForegroundColorSpan(color), m.start(), m.end(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }
    }
}

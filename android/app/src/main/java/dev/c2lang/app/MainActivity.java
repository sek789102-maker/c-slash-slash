package dev.c2lang.app;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.Editable;
import android.text.InputType;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.TextWatcher;
import android.text.style.ForegroundColorSpan;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.util.ArrayList;
import java.util.List;

/** Editor + output console for C// programs, run by the built-in interpreter. */
public final class MainActivity extends Activity {
    private static final int BG = 0xFF1E1E2E;
    private static final int PANEL = 0xFF181825;
    private static final int ERROR = 0xFFF38BA8;
    private static final int DIM = 0xFF7F849C;
    private static final String[] KEYS = {"Tab", "{", "}", "(", ")", "[", "]", ";", ":", "=", "\"", "<", ">",
            "+", "-", "*", "/", "@", "&", "|", "!", ".", ",", "_"};

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final List<String> exampleNames = new ArrayList<>();
    private final List<String> exampleSources = new ArrayList<>();
    private EditText editor;
    private TextView output;
    private ScrollView outputScroll;
    private Button runButton;
    private Button stopButton;
    private boolean running;
    private final Runnable rehighlight = () -> Highlighter.apply(editor.getText());

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(PANEL);
        loadExamples();
        setContentView(buildUi());
        String saved = prefs().getString("source", null);
        editor.setText(saved != null ? saved : exampleSources.isEmpty() ? "print(\"Hello, C//!\");\n" : exampleSources.get(0));
        output.setText("C// " + Native.text(Native.version()) + " — tap ▶ Run\n");
        output.setTextColor(DIM);
        // `adb shell am start -n dev.c2lang.app/.MainActivity --ez autorun true` runs the
        // program at once (used by the CI smoke test, which reads the result from logcat).
        if (getIntent().getBooleanExtra("autorun", false)) run();
    }

    @Override
    protected void onPause() {
        super.onPause();
        prefs().edit().putString("source", editor.getText().toString()).apply();
    }

    private SharedPreferences prefs() {
        return getSharedPreferences("c2", MODE_PRIVATE);
    }

    private void loadExamples() {
        String[] parts = Native.text(Native.examples()).split("\u0000", -1);
        for (int i = 0; i + 1 < parts.length; i += 2) {
            exampleNames.add(parts[i]);
            exampleSources.add(parts[i + 1]);
        }
    }

    private int dp(float v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    private Button button(String label, View.OnClickListener click) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextSize(14);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setPadding(dp(10), 0, dp(10), 0);
        b.setOnClickListener(click);
        return b;
    }

    private View buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);
        root.setFitsSystemWindows(true);

        LinearLayout bar = new LinearLayout(this);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setBackgroundColor(PANEL);
        bar.setPadding(dp(8), dp(2), dp(4), dp(2));
        TextView title = new TextView(this);
        title.setText("C//");
        title.setTextColor(0xFF89B4FA);
        title.setTextSize(20);
        title.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        bar.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        bar.addView(button("Examples", v -> showExamples()));
        bar.addView(button("Format", v -> format()));
        stopButton = button("■", v -> Native.cancel());
        stopButton.setEnabled(false);
        bar.addView(stopButton);
        runButton = button("▶ Run", v -> run());
        bar.addView(runButton);
        root.addView(bar);

        editor = new EditText(this);
        editor.setTypeface(Typeface.MONOSPACE);
        editor.setTextSize(13);
        editor.setTextColor(Highlighter.TEXT);
        editor.setBackgroundColor(BG);
        editor.setGravity(Gravity.TOP | Gravity.START);
        editor.setHorizontallyScrolling(true);
        editor.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE
                | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        editor.setPadding(dp(8), dp(8), dp(8), dp(8));
        editor.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void onTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void afterTextChanged(Editable s) {
                ui.removeCallbacks(rehighlight);
                ui.postDelayed(rehighlight, 250);
            }
        });
        root.addView(editor, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 3));

        HorizontalScrollView keyScroll = new HorizontalScrollView(this);
        keyScroll.setBackgroundColor(PANEL);
        LinearLayout keys = new LinearLayout(this);
        for (String k : KEYS) {
            Button b = button(k, v -> insert(k.equals("Tab") ? "    " : k));
            b.setTypeface(Typeface.MONOSPACE);
            keys.addView(b, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40)));
        }
        keyScroll.addView(keys);
        root.addView(keyScroll);

        outputScroll = new ScrollView(this);
        outputScroll.setBackgroundColor(PANEL);
        output = new TextView(this);
        output.setTypeface(Typeface.MONOSPACE);
        output.setTextSize(12);
        output.setTextIsSelectable(true);
        output.setPadding(dp(8), dp(8), dp(8), dp(8));
        outputScroll.addView(output);
        root.addView(outputScroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 2));
        return root;
    }

    private void insert(String s) {
        int a = Math.max(editor.getSelectionStart(), 0);
        int b = Math.max(editor.getSelectionEnd(), 0);
        editor.getText().replace(Math.min(a, b), Math.max(a, b), s);
    }

    private void showExamples() {
        new AlertDialog.Builder(this)
                .setTitle("Examples")
                .setItems(exampleNames.toArray(new String[0]), (d, i) -> editor.setText(exampleSources.get(i)))
                .show();
    }

    private void format() {
        String r = Native.text(Native.format(Native.bytes(editor.getText().toString())));
        if (r.startsWith("1")) {
            int cursor = editor.getSelectionStart();
            editor.setText(r.substring(1));
            editor.setSelection(Math.min(Math.max(cursor, 0), editor.length()));
        } else {
            showOutput("", r.substring(1), "");
        }
    }

    private void run() {
        if (running) return;
        running = true;
        runButton.setEnabled(false);
        stopButton.setEnabled(true);
        output.setTextColor(DIM);
        output.setText("Running…\n");
        String source = editor.getText().toString();
        String tmp = getCacheDir().getAbsolutePath();
        long start = System.nanoTime();
        ui.postDelayed(new Runnable() {
            @Override
            public void run() {
                if (!running) return;
                String live = Native.text(Native.output());
                output.setText(live.isEmpty() ? "Running…\n" : live + "\n[running…]");
                ui.postDelayed(this, 250);
            }
        }, 250);
        new Thread(() -> {
            Native.Result r = Native.runProgram(source, tmp);
            double ms = (System.nanoTime() - start) / 1e6;
            String footer = String.format("\n[exit %d · %.0f ms]", r.exitCode, ms);
            Log.i("C2", "exit " + r.exitCode + "\n" + r.stdout + r.error);
            ui.post(() -> {
                running = false;
                runButton.setEnabled(true);
                stopButton.setEnabled(false);
                showOutput(r.stdout, r.error, footer);
            });
        }, "c2-run").start();
    }

    private void showOutput(String out, String err, String footer) {
        SpannableStringBuilder text = new SpannableStringBuilder(out);
        int s = text.length();
        text.append(err);
        text.setSpan(new ForegroundColorSpan(ERROR), s, text.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        s = text.length();
        text.append(footer);
        text.setSpan(new ForegroundColorSpan(DIM), s, text.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        output.setTextColor(Highlighter.TEXT);
        output.setText(text);
        outputScroll.post(() -> outputScroll.fullScroll(View.FOCUS_UP));
    }
}

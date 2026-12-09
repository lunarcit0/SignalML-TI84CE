/* SignalML-CE v0.10 - shared FFT kernel, reduced storage, no printf. */
#include <tice.h>
#include <graphx.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#define PI 3.141592653589793
#define N 128
#define HALF (N / 2)

static float signal[N], spectrum[HALF + 1];
static float fftReal[N], fftImag[N];
static float reference[HALF + 1];
static bool useFFT, noiseEnabled, filterEnabled, highPass;
static bool composite, frequencyView;
static int amplitude = 10, frequency = 5, cutoff = 15;

static void generateSignal(void)
{
    for (int n = 0; n < N; ++n) {
        float t = (float)n / N;
        signal[n] = (amplitude / 10.0) * sin(2 * PI * frequency * t);
        if (composite) {
            signal[n] += 0.6 * sin(2 * PI * 12 * t);
            signal[n] += 0.3 * sin(2 * PI * 25 * t);
        }
        if (noiseEnabled)
            signal[n] += 0.4 * sin(2 * PI * 45 * t);
    }
}

static float magnitude(float r, float i, int k)
{
    float m = sqrt(r*r + i*i) / N;
    return (k > 0 && k < HALF) ? 2*m : m;
}

static void computeDFT(void)
{
    for (int k = 0; k <= HALF; ++k) {
        float r = 0, i = 0;
        for (int n = 0; n < N; ++n) {
            float angle = 2 * PI * k * n / N;
            r += signal[n] * cos(angle);
            i -= signal[n] * sin(angle);
        }
        spectrum[k] = magnitude(r, i, k);
    }
}

/* Shared in-place radix-2 kernel. Direction is +1 for inverse. */
static __attribute__((noinline)) void transform(int direction)
{
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = HALF;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            float t = fftReal[i]; fftReal[i] = fftReal[j]; fftReal[j] = t;
            t = fftImag[i]; fftImag[i] = fftImag[j]; fftImag[j] = t;
        }
    }
    for (int len = 2; len <= N; len *= 2) {
        float angle = direction * 2 * PI / len;
        float wr = cos(angle), wi = sin(angle);
        for (int i = 0; i < N; i += len) {
            float ur = 1, ui = 0;
            for (int j = 0; j < len / 2; ++j) {
                int a = i+j, b = a+len/2;
                float tr = ur*fftReal[b] - ui*fftImag[b];
                float ti = ur*fftImag[b] + ui*fftReal[b];
                fftReal[b] = fftReal[a]-tr;
                fftImag[b] = fftImag[a]-ti;
                fftReal[a] += tr; fftImag[a] += ti;
                float next = ur*wr-ui*wi;
                ui = ur*wi+ui*wr; ur = next;
            }
        }
    }
}

static void computeFFT(void)
{
    for (int n = 0; n < N; ++n) { fftReal[n] = signal[n]; fftImag[n] = 0; }
    transform(-1);
    for (int k = 0; k <= HALF; ++k)
        spectrum[k] = magnitude(fftReal[k], fftImag[k], k);
}

static void applyFilter(void)
{
    computeFFT();
    for (int k = 0; k < N; ++k) {
        int f = k <= HALF ? k : N-k;
        if (highPass ? f < cutoff : f > cutoff) {
            fftReal[k] = fftImag[k] = 0;
            if (k <= HALF) spectrum[k] = 0;
        }
    }
    if (!frequencyView) {
        transform(1);
        /* Reuse the signal buffer; regenerate raw samples on next update. */
        for (int n = 0; n < N; ++n) signal[n] = fftReal[n]/N;
    }
}

/* Small numeric formatter avoids pulling in the printf implementation. */
static char *digits(char *p, unsigned long v, unsigned int width)
{
    char tmp[12]; unsigned int i = 0;
    do { tmp[i++] = '0' + v%10; v /= 10; } while (v);
    while (i < width) tmp[i++] = '0';
    while (i) *p++ = tmp[--i];
    *p = 0;
    return p;
}

static void numberXY(const char *label, float value, unsigned int decimals,
                     int x, int y)
{
    char buf[64], *p = buf;
    unsigned long scale = 1;
    while (*label) *p++ = *label++;
    for (unsigned int i = 0; i < decimals; ++i) scale *= 10;
    /* All displayed values are nonnegative. Avoid integer overflow. */
    if (!(value >= 0) || value >= 1000000.0f) {
        gfx_PrintStringXY("Out of range", x, y); return;
    }
    unsigned long whole = (unsigned long)value;
    unsigned long frac = (unsigned long)((value-whole)*scale+0.5f);
    if (frac >= scale) { ++whole; frac = 0; }
    p = digits(p, whole, 1);
    if (decimals) { *p++ = '.'; digits(p, frac, decimals); }
    gfx_PrintStringXY(buf, x, y);
}

static void benchmark(void)
{
    clock_t start, elapsed;
    float dftTime, fftTime, maxError = 0;
    generateSignal(); /* Always benchmark the original, unfiltered samples. */
    gfx_FillScreen(255);
    gfx_PrintStringXY("Running benchmark...", 60, 110);
    gfx_SwapDraw();
    start = clock(); computeDFT(); elapsed = clock()-start;
    dftTime = (float)elapsed / CLOCKS_PER_SEC;
    for (int k = 0; k <= HALF; ++k) reference[k] = spectrum[k];
    start = clock(); computeFFT(); elapsed = clock()-start;
    fftTime = (float)elapsed / CLOCKS_PER_SEC;
    for (int k = 0; k <= HALF; ++k) {
        float e = fabs(reference[k]-spectrum[k]);
        if (e > maxError) maxError = e;
    }
    gfx_FillScreen(255);
    gfx_PrintStringXY("SIGNALML-CE | BENCHMARK", 10, 10);
    numberXY("Samples: ", N, 0, 10, 40);
    numberXY("DFT (s): ", dftTime, 4, 10, 65);
    numberXY("FFT (s): ", fftTime, 4, 10, 90);
    if (fftTime > 0) numberXY("Speedup (x): ", dftTime/fftTime, 2, 10, 115);
    else gfx_PrintStringXY("FFT below timer resolution", 10, 115);
    numberXY("Max error: ", maxError, 8, 10, 140);
    gfx_PrintStringXY("ENTER: Return", 10, 215);
    gfx_SwapDraw();
    while (os_GetCSC() != sk_Enter) {}
}

static void render(void)
{
    gfx_FillScreen(255);
    gfx_SetColor(0);
    gfx_PrintStringXY("SignalML-CE v0.10", 10, 5);
    numberXY(highPass ? "HPF Hz: " : "LPF Hz: ", cutoff, 0, 190, 5);
    gfx_PrintStringXY(frequencyView ? (filterEnabled || useFFT ?
        "FFT spectrum (Hz)" : "DFT spectrum (Hz)") : "Time domain", 10, 20);
    gfx_PrintStringXY(filterEnabled ? "Filter ON" : "Filter OFF", 230, 20);
    numberXY("A: ", amplitude/10.0f, 1, 10, 32);
    numberXY("F Hz: ", frequency, 0, 100, 32);
    gfx_PrintStringXY(composite ? "Mixed" : "Single", 190, 32);
    if (noiseEnabled) gfx_PrintStringXY("Noise", 260, 32);
    gfx_Line(20, 45, 20, 195);
    if (frequencyView) {
        gfx_Line(20, 195, 300, 195);
        for (int k = 0; k <= HALF; ++k) {
            int x = 20+280*k/HALF;
            int h = 45*spectrum[k];
            if (h > 149) h = 149;
            gfx_SetColor(31); gfx_Line(x, 194, x, 194-h);
            if (k%16 == 0) numberXY("", k, 0, x-5, 200);
        }
    } else {
        gfx_Line(20, 120, 300, 120);
        gfx_SetColor(31);
        for (int n = 0; n < N-1; ++n)
            gfx_Line(20+280*n/(N-1), 120-25*signal[n],
                     20+280*(n+1)/(N-1), 120-25*signal[n+1]);
    }
    gfx_PrintStringXY("GRAPH: View  ZOOM: FFT  TRACE: Mix", 10, 215);
    gfx_PrintStringXY("Y=: Noise  MODE: Filter  +/-: Cutoff", 10, 228);
    gfx_SwapDraw();
}

int main(void)
{
    gfx_Begin(); gfx_SetDrawBuffer();
    generateSignal(); render();
    while (1) {
        uint8_t key = os_GetCSC();
        if (key == sk_Clear) break;
        switch (key) {
        case sk_Up: if (amplitude < 20) ++amplitude; break;
        case sk_Down: if (amplitude > 1) --amplitude; break;
        case sk_Right: if (frequency < 30) ++frequency; break;
        case sk_Left: if (frequency > 1) --frequency; break;
        case sk_Trace: composite = !composite; break;
        case sk_Graph: frequencyView = !frequencyView; break;
        case sk_Zoom: useFFT = !useFFT; frequencyView = true; break;
        case sk_Window: benchmark(); break;
        case sk_Yequ: noiseEnabled = !noiseEnabled; break;
        case sk_Mode: filterEnabled = !filterEnabled; frequencyView = false; break;
        case sk_Del: highPass = !highPass; break;
        case sk_Add: if (cutoff < 63) ++cutoff; break;
        case sk_Sub: if (cutoff > 1) --cutoff; break;
        case sk_Enter:
            amplitude = 10; frequency = 5; cutoff = 15;
            composite = frequencyView = useFFT = noiseEnabled = filterEnabled = highPass = false;
            break;
        default: continue;
        }
        generateSignal();
        if (frequencyView && !filterEnabled && !useFFT) {
            gfx_FillScreen(255);
            gfx_PrintStringXY("Computing DFT...", 70, 110);
            gfx_SwapDraw();
        }
        if (filterEnabled) applyFilter();
        else if (frequencyView) { if (useFFT) computeFFT(); else computeDFT(); }
        render();
    }
    gfx_End();
    return 0;
}

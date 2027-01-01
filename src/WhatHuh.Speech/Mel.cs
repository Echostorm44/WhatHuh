using System.Numerics;

namespace WhatHuh.Speech;

/// <summary>The log-mel spectrograms the encoders were trained on, from 16 kHz samples.</summary>
internal static class Mel
{
    private const int Fft = 512, Bins = 257, Hop = 160, Window = 400;

    // |STFT|^2, centred frames, the 400-sample window in the middle of each 512.
    private static float[][] Power(float[] x, int frames)
    {
        double[] window = new double[Window];
        for (int i = 0; i < Window; i++) window[i] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (Window - 1));
        var result = new float[frames][];
        Parallel.For(0, frames, f =>
        {
            var z = new Complex[Fft];
            for (int i = 0; i < Window; i++)
            {
                int at = f * Hop - Fft / 2 + (Fft - Window) / 2 + i;
                z[i + (Fft - Window) / 2] = at >= 0 && at < x.Length ? x[at] * window[i] : 0;
            }
            Transform(z);
            float[] power = new float[Bins];
            for (int b = 0; b < Bins; b++) power[b] = (float)(z[b].Real * z[b].Real + z[b].Imaginary * z[b].Imaginary);
            result[f] = power;
        });
        return result;
    }

    private static void Transform(Complex[] z)
    {
        int n = z.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) (z[i], z[j]) = (z[j], z[i]);
        }
        for (int size = 2; size <= n; size <<= 1)
            for (int k = 0; k < size / 2; k++)
            {
                Complex turn = Complex.FromPolarCoordinates(1, -2 * Math.PI * k / size);
                for (int s = k; s < n; s += size)
                {
                    Complex even = z[s], odd = z[s + size / 2] * turn;
                    z[s] = even + odd;
                    z[s + size / 2] = even - odd;
                }
            }
    }

    /// <summary>NeMo's features: preemphasis, log mel (the model's own filterbank), each band normalised over the clip. [frames][128].</summary>
    public static float[] Nemo(float[] x, float[] bank, out int frames)
    {
        const int mels = 128;
        float[] emphasised = new float[x.Length];
        emphasised[0] = x[0];
        for (int i = 1; i < x.Length; i++) emphasised[i] = x[i] - 0.97f * x[i - 1];
        frames = x.Length / Hop;
        float[][] power = Power(emphasised, frames);
        float[] y = new float[frames * mels];
        int count = frames;
        Parallel.For(0, mels, m =>
        {
            double mean = 0, spread = 0;
            for (int f = 0; f < count; f++)
            {
                double sum = 0;
                for (int b = 0; b < Bins; b++) sum += (double)bank[m * Bins + b] * power[f][b];
                double value = Math.Log(sum + Math.Pow(2, -24));
                y[f * mels + m] = (float)value;
                mean += value;
            }
            mean /= count;
            for (int f = 0; f < count; f++) spread += (y[f * mels + m] - mean) * (y[f * mels + m] - mean);
            double deviation = Math.Sqrt(spread / (count - 1)) + 1e-5;
            for (int f = 0; f < count; f++) y[f * mels + m] = (float)((y[f * mels + m] - mean) / deviation);
        });
        return y;
    }

    /// <summary>
    /// Whisper's features: log mel, nothing more than 8 below the loudest (they're powers of ten), scaled. [frames][bands], with
    /// <paramref name="silence"/> frames after the clip's own.
    /// </summary>
    public static float[] Whisper(float[] x, int bands, int silence, out int frames)
    {
        const int half = Window / 2, bins = half + 1;
        frames = (x.Length + Hop - 1) / Hop;
        float[] bank = SlaneyBank(bands, bins), y = new float[(frames + silence) * bands];
        // A window folded on its middle gives the real part from sums and the imaginary part from differences.
        float[][] cosines = new float[bins][], sines = new float[bins][];
        for (int b = 0; b < bins; b++)
        {
            (cosines[b], sines[b]) = (new float[half + 1], new float[half + 1]);
            for (int i = 0; i <= half; i++)
            {
                (double sine, double cosine) = Math.SinCos(2 * Math.PI * (b * i % Window) / Window);
                (cosines[b][i], sines[b][i]) = ((float)cosine, (float)sine);
            }
        }
        (int From, int To)[] spans = [.. Enumerable.Range(0, bands).Select(m =>
            (Array.FindIndex(bank, m * bins, bins, v => v > 0) - m * bins, Array.FindLastIndex(bank, (m + 1) * bins - 1, bins, v => v > 0) - m * bins + 1))];
        y.AsSpan().Fill(-10);
        Parallel.For(0, frames, f =>
        {
            float At(int i)
            {
                int at = Math.Abs(f * Hop - half + i);
                float hann = 0.5f - 0.5f * MathF.Cos(2 * MathF.PI * i / Window);
                return at < x.Length ? x[at] * hann : 0;
            }
            float[] sums = new float[half + 1], differences = new float[half + 1], power = new float[bins];
            sums[half] = At(half);
            for (int i = 1; i < half; i++)
            {
                float a = At(i), b = At(Window - i);
                (sums[i], differences[i]) = (a + b, a - b);
            }
            for (int b = 0; b < bins; b++)
            {
                float real = Dot(sums, cosines[b]), imaginary = Dot(differences, sines[b]);
                power[b] = real * real + imaginary * imaginary;
            }
            for (int m = 0; m < bands; m++)
            {
                float sum = 0;
                for (int b = spans[m].From; b < spans[m].To; b++) sum += bank[m * bins + b] * power[b];
                y[f * bands + m] = MathF.Log10(Math.Max(sum, 1e-10f));
            }
        });
        float least = y.Max() - 8;
        for (int i = 0; i < y.Length; i++) y[i] = (Math.Max(y[i], least) + 4) / 4;
        return y;
    }

    private static float Dot(float[] a, float[] b)
    {
        Vector<float> sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count) sum += new Vector<float>(a, i) * new Vector<float>(b, i);
        float total = Vector.Sum(sum);
        for (; i < a.Length; i++) total += a[i] * b[i];
        return total;
    }

    /// <summary>The Slaney filterbank librosa makes, [bands][bins], for 16 kHz.</summary>
    public static float[] SlaneyBank(int bands, int bins = Bins)
    {
        const double linear = 200.0 / 3, bend = 1000;
        double step = Math.Log(6.4) / 27;
        double ToMel(double hz) => hz < bend ? hz / linear : bend / linear + Math.Log(hz / bend) / step;
        double ToHz(double mel) => mel < bend / linear ? mel * linear : bend * Math.Exp(step * (mel - bend / linear));
        double[] points = [.. Enumerable.Range(0, bands + 2).Select(i => ToHz(ToMel(8000) * i / (bands + 1)))];
        float[] bank = new float[bands * bins];
        for (int m = 0; m < bands; m++)
        {
            for (int b = 0; b < bins; b++)
            {
                double hz = 8000.0 * b / (bins - 1);
                double weight = Math.Min((hz - points[m]) / (points[m + 1] - points[m]), (points[m + 2] - hz) / (points[m + 2] - points[m + 1]));
                bank[m * bins + b] = (float)(Math.Max(0, weight) * 2 / (points[m + 2] - points[m]));
            }
        }
        return bank;
    }
}

using System.Numerics;

namespace WhatHuh.Speech;

/// <summary>The log-mel spectrograms the two encoders were trained on, from 16 kHz samples.</summary>
internal static class Mel
{
    private const int Fft = 512, Bins = 257, Hop = 160, Window = 400;

    // |STFT|^2, centred frames, the 400-sample window in the middle of each 512.
    private static float[][] Power(float[] x, bool periodic, bool reflect, int frames)
    {
        double[] window = new double[Window];
        for (int i = 0; i < Window; i++) window[i] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (periodic ? Window : Window - 1));
        var result = new float[frames][];
        Parallel.For(0, frames, f =>
        {
            var z = new Complex[Fft];
            for (int i = 0; i < Window; i++)
            {
                int at = f * Hop - Fft / 2 + (Fft - Window) / 2 + i;
                if (reflect) { if (at < 0) at = -at; if (at >= x.Length) at = 2 * (x.Length - 1) - at; }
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
        float[][] power = Power(emphasised, periodic: false, reflect: false, frames);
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

    /// <summary>The Slaney filterbank librosa makes, [bands][257], for 16 kHz.</summary>
    public static float[] SlaneyBank(int bands)
    {
        const double linear = 200.0 / 3, bend = 1000;
        double step = Math.Log(6.4) / 27;
        double ToMel(double hz) => hz < bend ? hz / linear : bend / linear + Math.Log(hz / bend) / step;
        double ToHz(double mel) => mel < bend / linear ? mel * linear : bend * Math.Exp(step * (mel - bend / linear));
        double[] points = [.. Enumerable.Range(0, bands + 2).Select(i => ToHz(ToMel(8000) * i / (bands + 1)))];
        float[] bank = new float[bands * Bins];
        for (int m = 0; m < bands; m++)
        {
            for (int b = 0; b < Bins; b++)
            {
                double hz = 8000.0 * b / (Bins - 1);
                double weight = Math.Min((hz - points[m]) / (points[m + 1] - points[m]), (points[m + 2] - hz) / (points[m + 2] - points[m + 1]));
                bank[m * Bins + b] = (float)(Math.Max(0, weight) * 2 / (points[m + 2] - points[m]));
            }
        }
        return bank;
    }

    /// <summary>Granite's: torchaudio's MelSpectrogram (HTK, 80 bands), log10 within 8 of the peak, two frames stacked. [frames][160].</summary>
    public static float[] Granite(float[] x, out int frames)
    {
        const int mels = 80;
        double ToMel(double f) => 2595 * Math.Log10(1 + f / 700);
        double[] points = [.. Enumerable.Range(0, mels + 2).Select(i => 700 * (Math.Pow(10, ToMel(8000) * i / (mels + 1) / 2595) - 1))];
        int all = x.Length / Hop + 1, even = all / 2 * 2;
        float[][] power = Power(x, periodic: true, reflect: true, all);
        float[] y = new float[all * mels];
        Parallel.For(0, all, f =>
        {
            for (int m = 0; m < mels; m++)
            {
                double sum = 0;
                for (int b = 0; b < Bins; b++)
                {
                    double hz = 8000.0 * b / (Bins - 1);
                    double weight = Math.Min((hz - points[m]) / (points[m + 1] - points[m]), (points[m + 2] - hz) / (points[m + 2] - points[m + 1]));
                    if (weight > 0) sum += weight * power[f][b];
                }
                y[f * mels + m] = (float)Math.Log10(Math.Max(sum, 1e-10));
            }
        });
        float floor = y.Max() - 8;
        for (int i = 0; i < y.Length; i++) y[i] = Math.Max(y[i], floor) / 4 + 1;
        frames = even / 2;
        return y[..(even * mels)];
    }
}

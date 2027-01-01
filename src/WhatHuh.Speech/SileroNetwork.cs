using System.Numerics;
using System.Runtime.InteropServices;

namespace WhatHuh.Speech;

/// <summary>
/// Silero VAD 5 at 16 kHz, which says how likely it is that someone is speaking in each 32 ms. It's so small that it runs on the
/// processor: a spectrum of four frames, four convolutions that bring them down to one, and an LSTM that remembers what came before.
/// </summary>
public sealed class SileroNetwork
{
    /// <summary>How many samples each answer is for.</summary>
    public const int Window = 512;

    // Each window is heard with the end of the one before it, and its own end mirrored
    private const int Context = 64, Mirrored = 64, Heard = Context + Window;
    private const int FrameLength = 256, FrameStep = 128, Frames = 4, Bins = FrameLength / 2 + 1;
    private const int Size = 128;

    private readonly Layer spectrum, first, second, third, fourth, memory, answer;
    private readonly float[] context = new float[Context], hidden = new float[Size], cell = new float[Size];

    /// <param name="path">Silero's own ONNX file.</param>
    public SileroNetwork(string path)
    {
        Dictionary<string, float[]> tensors;
        try
        {
            // The file holds two networks, and the other is for 8 kHz
            tensors = OnnxFile.ReadBranch(File.ReadAllBytes(path), "then_branch");
        }
        catch (Exception e) when (e is InvalidDataException or ArgumentException or IndexOutOfRangeException or OverflowException)
        {
            throw Damaged();
        }

        float[] Take(string name, int length) =>
            tensors.TryGetValue(name, out float[]? values) && values.Length == length ? values : throw Damaged();
        Layer Convolution(int i, int inputs, int outputs) => new(
            SwapLast(Take($"encoder.{i}.reparam_conv.weight", outputs * inputs * 3), inputs, 3),
            Take($"encoder.{i}.reparam_conv.bias", outputs));
        InvalidDataException Damaged() =>
            new($"The voice detection model is damaged or isn't Silero VAD 5. Delete {path} and it will be downloaded again.");

        spectrum = new Layer(Take("stft.forward_basis_buffer", 2 * Bins * FrameLength), new float[2 * Bins]);
        first = Convolution(0, Bins, 128);
        second = Convolution(1, 128, 64);
        third = Convolution(2, 64, 64);
        fourth = Convolution(3, 64, Size);
        memory = new Layer(
            Join(Take("decoder.rnn.weight_ih", 4 * Size * Size), Take("decoder.rnn.weight_hh", 4 * Size * Size), Size),
            [.. Take("decoder.rnn.bias_ih", 4 * Size).Zip(Take("decoder.rnn.bias_hh", 4 * Size), (a, b) => a + b)]);
        answer = new Layer(Take("decoder.decoder.2.weight", Size), Take("decoder.decoder.2.bias", 1));
    }

    /// <summary>Forgets what it heard, ready for another recording.</summary>
    public void Reset()
    {
        Array.Clear(context);
        Array.Clear(hidden);
        Array.Clear(cell);
    }

    /// <summary>How likely speech is in each window of the next part of a recording, from 0 to 1.</summary>
    /// <param name="samples">Mono, at 16 kHz. If the last window is cut short, the rest of it counts as silence.</param>
    public float[] Listen(ReadOnlySpan<float> samples)
    {
        var answers = new float[(samples.Length + Window - 1) / Window];
        var heard = new float[Context + answers.Length * Window];
        context.CopyTo(heard, 0);
        samples.CopyTo(heard.AsSpan(Context));
        heard.AsSpan(answers.Length * Window).CopyTo(context);

        // Only the memory needs the windows in order
        var features = new float[answers.Length * Size];
        Parallel.For(0, answers.Length, () => new Scratch(), (i, _, scratch) =>
        {
            Encode(heard.AsSpan(i * Window, Heard), features.AsSpan(i * Size, Size), scratch);
            return scratch;
        }, _ => { });

        Span<float> input = stackalloc float[2 * Size];
        Span<float> gates = stackalloc float[4 * Size];
        Span<float> speech = stackalloc float[1];
        for (int i = 0; i < answers.Length; i++)
        {
            features.AsSpan(i * Size, Size).CopyTo(input);
            hidden.CopyTo(input[Size..]);
            memory.Apply(input, gates);
            for (int j = 0; j < Size; j++)
            {
                cell[j] = Sigmoid(gates[Size + j]) * cell[j] + Sigmoid(gates[j]) * MathF.Tanh(gates[2 * Size + j]);
                hidden[j] = Sigmoid(gates[3 * Size + j]) * MathF.Tanh(cell[j]);
                input[j] = Math.Max(0, hidden[j]);
            }
            answer.Apply(input[..Size], speech);
            answers[i] = Sigmoid(speech[0]);
        }
        return answers;
    }

    private void Encode(ReadOnlySpan<float> heard, Span<float> features, Scratch scratch)
    {
        heard.CopyTo(scratch.Padded);
        for (int i = 0; i < Mirrored; i++)
        {
            scratch.Padded[Heard + i] = heard[Heard - 2 - i];
        }

        for (int t = 0; t < Frames; t++)
        {
            spectrum.Apply(scratch.Padded.AsSpan(t * FrameStep, FrameLength), scratch.Waves);
            for (int i = 0; i < Bins; i++)
            {
                float real = scratch.Waves[i], imaginary = scratch.Waves[Bins + i];
                scratch.Loudness[(t + 1) * Bins + i] = MathF.Sqrt(real * real + imaginary * imaginary);
            }
        }

        Convolve(first, scratch.Loudness, Bins, 1, scratch.First.AsSpan(128, 4 * 128));
        Convolve(second, scratch.First, 128, 2, scratch.Second.AsSpan(64, 2 * 64));
        Convolve(third, scratch.Second, 64, 2, scratch.Third.AsSpan(64, 64));
        Convolve(fourth, scratch.Third, 64, 1, features);
    }

    /// <summary>A convolution over three frames and a ReLU.</summary>
    /// <param name="input">Frame after frame, with an empty one at each end.</param>
    private static void Convolve(Layer layer, ReadOnlySpan<float> input, int channels, int step, Span<float> output)
    {
        for (int t = 0; t * layer.Outputs < output.Length; t++)
        {
            Span<float> frame = output.Slice(t * layer.Outputs, layer.Outputs);
            layer.Apply(input.Slice(t * step * channels, 3 * channels), frame);
            foreach (ref float value in frame)
            {
                value = Math.Max(0, value);
            }
        }
    }

    private static float Sigmoid(float x) => 1 / (1 + MathF.Exp(-x));

    /// <summary>Swaps the last two sizes of [any, rows, columns].</summary>
    private static float[] SwapLast(float[] values, int rows, int columns)
    {
        var swapped = new float[values.Length];
        for (int start = 0; start < values.Length; start += rows * columns)
        {
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < columns; c++)
                {
                    swapped[start + c * rows + r] = values[start + r * columns + c];
                }
            }
        }
        return swapped;
    }

    /// <summary>Puts two matrices side by side.</summary>
    private static float[] Join(float[] left, float[] right, int columns)
    {
        var joined = new float[left.Length + right.Length];
        for (int from = 0; from < left.Length; from += columns)
        {
            left.AsSpan(from, columns).CopyTo(joined.AsSpan(2 * from));
            right.AsSpan(from, columns).CopyTo(joined.AsSpan(2 * from + columns));
        }
        return joined;
    }

    /// <summary>One thread's working memory. The convolutions' inputs have an empty frame at each end.</summary>
    private sealed class Scratch
    {
        public readonly float[] Padded = new float[Heard + Mirrored];
        public readonly float[] Waves = new float[2 * Bins];
        public readonly float[] Loudness = new float[(Frames + 2) * Bins];
        public readonly float[] First = new float[(4 + 2) * 128];
        public readonly float[] Second = new float[(2 + 2) * 64];
        public readonly float[] Third = new float[(1 + 2) * 64];
    }

    /// <summary>Multiplies by a matrix and adds a bias.</summary>
    private sealed class Layer(float[] weights, float[] bias)
    {
        private readonly int inputs = weights.Length / bias.Length;

        public int Outputs => bias.Length;

        public void Apply(ReadOnlySpan<float> input, Span<float> output)
        {
            for (int i = 0; i < bias.Length; i++)
            {
                output[i] = bias[i] + Dot(weights.AsSpan(i * inputs, inputs), input);
            }
        }

        private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            b = b[..a.Length];
            ReadOnlySpan<Vector<float>> wideA = MemoryMarshal.Cast<float, Vector<float>>(a);
            ReadOnlySpan<Vector<float>> wideB = MemoryMarshal.Cast<float, Vector<float>>(b)[..wideA.Length];
            Vector<float> sum0 = default, sum1 = default, sum2 = default, sum3 = default;
            int i = 0;
            for (; i + 4 <= wideA.Length; i += 4)
            {
                sum0 += wideA[i] * wideB[i];
                sum1 += wideA[i + 1] * wideB[i + 1];
                sum2 += wideA[i + 2] * wideB[i + 2];
                sum3 += wideA[i + 3] * wideB[i + 3];
            }
            for (; i < wideA.Length; i++)
            {
                sum0 += wideA[i] * wideB[i];
            }
            float sum = Vector.Sum(sum0 + sum1 + sum2 + sum3);
            for (int j = wideA.Length * Vector<float>.Count; j < a.Length; j++)
            {
                sum += a[j] * b[j];
            }
            return sum;
        }
    }
}

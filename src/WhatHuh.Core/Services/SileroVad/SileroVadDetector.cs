using WhatHuh.Core.Models;
using WhatHuh.Speech;

namespace WhatHuh.Core.Services.SileroVad;

public class SileroVadDetector
{
    private readonly SileroNetwork Model;
    private readonly float Threshold;
    private readonly float NegThreshold;
    private const int SamplingRate = Recording.SampleRate;
    private const int WindowSizeSample = SileroNetwork.Window;
    private const int WindowsAtOnce = 1024;
    private readonly float MinSpeechSamples;
    private readonly float SpeechPadSamples;
    private readonly float MaxSpeechSamples;
    private readonly float MinSilenceSamples;
    private readonly float MinSilenceSamplesAtMaxSpeech;
    private int AudioLengthSamples;
    private const float ThresholdGap = 0.15f;

    public SileroVadDetector(
        string modelPath, 
        float threshold = 0.5f, 
        int minSpeechDurationMs = 250, 
        float maxSpeechDurationSeconds = 30f,
        int minSilenceDurationMs = 100, 
        int speechPadMs = 30)
    {
        Model = new SileroNetwork(modelPath);
        Threshold = threshold;
        NegThreshold = threshold - ThresholdGap;
        MinSpeechSamples = SamplingRate * minSpeechDurationMs / 1000f;
        SpeechPadSamples = SamplingRate * speechPadMs / 1000f;
        MaxSpeechSamples = SamplingRate * maxSpeechDurationSeconds - WindowSizeSample - 2 * SpeechPadSamples;
        MinSilenceSamples = SamplingRate * minSilenceDurationMs / 1000f;
        MinSilenceSamplesAtMaxSpeech = SamplingRate * 98 / 1000f;
    }

    public List<SpeechSegment> GetSpeechSegments(Recording recording,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        Model.Reset();
        AudioLengthSamples = recording.Length;
        var speechProbList = new List<float>();
        var buffer = new float[WindowsAtOnce * WindowSizeSample];

        for (int start = 0; start < recording.Length; start += buffer.Length)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var read = recording.Read(start, buffer);
            speechProbList.AddRange(Model.Listen(buffer.AsSpan(0, read)));
            progress?.Report((double)(start + read) / recording.Length);
        }

        return CalculateProb(speechProbList);
    }

    private List<SpeechSegment> CalculateProb(List<float> speechProbList)
    {
        var result = new List<SpeechSegment>();
        bool triggered = false;
        int tempEnd = 0, prevEnd = 0, nextStart = 0;
        var segment = new SpeechSegment();

        for (int i = 0;i < speechProbList.Count;i++)
        {
            float speechProb = speechProbList[i];
            if (speechProb >= Threshold && tempEnd != 0)
            {
                tempEnd = 0;
                if (nextStart < prevEnd)
                {
                    nextStart = WindowSizeSample * i;
                }
            }

            if (speechProb >= Threshold && !triggered)
            {
                triggered = true;
                segment.StartOffset = WindowSizeSample * i;
                continue;
            }

            if (triggered && (WindowSizeSample * i) - segment.StartOffset > MaxSpeechSamples)
            {
                if (prevEnd != 0)
                {
                    segment.EndOffset = prevEnd;
                    result.Add(segment);
                    segment = new SpeechSegment();
                    if (nextStart < prevEnd)
                    {
                        triggered = false;
                    }
                    else
                    {
                        segment.StartOffset = nextStart;
                    }

                    prevEnd = 0;
                    nextStart = 0;
                    tempEnd = 0;
                }
                else
                {
                    segment.EndOffset = WindowSizeSample * i;
                    result.Add(segment);
                    segment = new SpeechSegment();
                    prevEnd = 0;
                    nextStart = 0;
                    tempEnd = 0;
                    triggered = false;
                    continue;
                }
            }

            if (speechProb < NegThreshold && triggered)
            {
                if (tempEnd == 0)
                {
                    tempEnd = WindowSizeSample * i;
                }

                if ((WindowSizeSample * i) - tempEnd > MinSilenceSamplesAtMaxSpeech)
                {
                    prevEnd = tempEnd;
                }

                if ((WindowSizeSample * i) - tempEnd < MinSilenceSamples)
                {
                    continue;
                }
                else
                {
                    segment.EndOffset = tempEnd;
                    if ((segment.EndOffset - segment.StartOffset) > MinSpeechSamples)
                    {
                        result.Add(segment);
                    }

                    segment = new SpeechSegment();
                    prevEnd = 0;
                    nextStart = 0;
                    tempEnd = 0;
                    triggered = false;
                    continue;
                }
            }
        }

        if (segment.StartOffset != null && (AudioLengthSamples - segment.StartOffset) > MinSpeechSamples)
        {
            segment.EndOffset = speechProbList.Count * WindowSizeSample;
            result.Add(segment);
        }

        ApplySpeechPadding(result);
        return MergeAndCalculateSeconds(result);
    }

    private void ApplySpeechPadding(List<SpeechSegment> result)
    {
        for (int i = 0;i < result.Count;i++)
        {
            var item = result[i];
            if (i == 0)
            {
                item.StartOffset = (int)Math.Max(0, item.StartOffset!.Value - SpeechPadSamples);
            }

            if (i != result.Count - 1)
            {
                var nextItem = result[i + 1];
                int silenceDuration = nextItem.StartOffset!.Value - item.EndOffset!.Value;
                if (silenceDuration < 2 * SpeechPadSamples)
                {
                    item.EndOffset += silenceDuration / 2;
                    nextItem.StartOffset = Math.Max(0, nextItem.StartOffset.Value - (silenceDuration / 2));
                }
                else
                {
                    item.EndOffset = (int)Math.Min(AudioLengthSamples, item.EndOffset.Value + SpeechPadSamples);
                    nextItem.StartOffset = (int)Math.Max(0, nextItem.StartOffset.Value - SpeechPadSamples);
                }
            }
            else
            {
                item.EndOffset = (int)Math.Min(AudioLengthSamples, item.EndOffset!.Value + SpeechPadSamples);
            }
        }
    }

    private static List<SpeechSegment> MergeAndCalculateSeconds(List<SpeechSegment> original)
    {
        var result = new List<SpeechSegment>();
        if (original == null || original.Count == 0)
        {
            return result;
        }

        int left = original[0].StartOffset!.Value;
        int right = original[0].EndOffset!.Value;

        if (original.Count > 1)
        {
            original.Sort((a, b) => a.StartOffset!.Value.CompareTo(b.StartOffset!.Value));
            for (int i = 1;i < original.Count;i++)
            {
                var segment = original[i];

                if (segment.StartOffset > right)
                {
                    result.Add(new SpeechSegment(left, right,
                        CalculateSecondByOffset(left), CalculateSecondByOffset(right)));
                    left = segment.StartOffset!.Value;
                    right = segment.EndOffset!.Value;
                }
                else
                {
                    right = Math.Max(right, segment.EndOffset!.Value);
                }
            }

            result.Add(new SpeechSegment(left, right,
                CalculateSecondByOffset(left), CalculateSecondByOffset(right)));
        }
        else
        {
            result.Add(new SpeechSegment(left, right,
                CalculateSecondByOffset(left), CalculateSecondByOffset(right)));
        }

        return result;
    }

    private static float CalculateSecondByOffset(int offset)
    {
        float secondValue = offset * 1.0f / SamplingRate;
        return (float)Math.Floor(secondValue * 1000.0f) / 1000.0f;
    }
}

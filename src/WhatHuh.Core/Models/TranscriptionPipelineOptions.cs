namespace WhatHuh.Core.Models;

public class TranscriptionPipelineOptions
{
    public string AppPath { get; set; } = string.Empty;
    public WhisperModelOption Model { get; set; } = null!;
    public string Language { get; set; } = "auto";
    public bool UseVad { get; set; } = true;
    public bool UseAudioFilter { get; set; } = false;
    public int BeamSize { get; set; } = 1;
}

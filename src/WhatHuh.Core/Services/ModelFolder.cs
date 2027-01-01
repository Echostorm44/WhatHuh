namespace WhatHuh.Core.Services;

/// <summary>
/// Where the models are kept: one folder for each user, so that the GUI, the CLI and later versions share them. A model next to
/// the program is used from there, as earlier versions kept them and a portable copy may.
/// </summary>
public static class ModelFolder
{
    public static string Shared { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "WhatHuh", "models");

    /// <summary>Where a model is, or where it goes once it's downloaded.</summary>
    public static string GetPath(string fileName)
    {
        var beside = Path.Combine(AppContext.BaseDirectory, fileName);
        return File.Exists(beside) ? beside : Path.Combine(Shared, fileName);
    }

    public static bool Has(string fileName) => File.Exists(GetPath(fileName));
}

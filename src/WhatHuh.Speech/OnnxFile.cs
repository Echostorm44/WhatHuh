using System.Runtime.InteropServices;
using System.Text;

namespace WhatHuh.Speech;

/// <summary>
/// The numbers in an ONNX file's graph. ONNX is protobuf: numbered fields, each a number or a run of bytes that can hold more fields.
/// </summary>
internal static class OnnxFile
{
    private const int ModelGraph = 7, GraphNode = 1, NodeAttribute = 5;
    private const int AttributeName = 1, AttributeTensor = 5, AttributeGraph = 6;
    private const int TensorType = 2, TensorName = 8, TensorBytes = 9, Float32 = 1;

    /// <summary>The float tensors by name in the <paramref name="branch"/> of each "If" at the top of the graph.</summary>
    public static Dictionary<string, float[]> ReadBranch(ReadOnlySpan<byte> file, string branch)
    {
        var tensors = new Dictionary<string, float[]>();
        var model = new Fields(file);
        while (model.Next())
        {
            if (model.Number != ModelGraph)
            {
                continue;
            }
            foreach (Range attribute in FindAttributes(model.Bytes))
            {
                ReadOnlySpan<byte> graph = ReadAttribute(model.Bytes[attribute], AttributeGraph, out string name);
                if (name == branch)
                {
                    ReadTensors(graph, tensors);
                }
            }
        }
        return tensors;
    }

    private static void ReadTensors(ReadOnlySpan<byte> graph, Dictionary<string, float[]> tensors)
    {
        foreach (Range attribute in FindAttributes(graph))
        {
            var fields = new Fields(ReadAttribute(graph[attribute], AttributeTensor, out _));
            string name = "";
            ulong type = 0;
            ReadOnlySpan<byte> bytes = default;
            while (fields.Next())
            {
                switch (fields.Number)
                {
                    case TensorType: type = fields.Value; break;
                    case TensorName: name = Encoding.UTF8.GetString(fields.Bytes); break;
                    case TensorBytes: bytes = fields.Bytes; break;
                }
            }
            if (type == Float32 && name != "")
            {
                tensors[name] = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
            }
        }
    }

    /// <summary>Where the attributes of the graph's nodes are.</summary>
    private static List<Range> FindAttributes(ReadOnlySpan<byte> graph)
    {
        var found = new List<Range>();
        var nodes = new Fields(graph);
        while (nodes.Next())
        {
            if (nodes.Number != GraphNode)
            {
                continue;
            }
            int start = nodes.Start;
            var node = new Fields(nodes.Bytes);
            while (node.Next())
            {
                if (node.Number == NodeAttribute)
                {
                    found.Add(new Range(start + node.Start, start + node.Start + node.Bytes.Length));
                }
            }
        }
        return found;
    }

    private static ReadOnlySpan<byte> ReadAttribute(ReadOnlySpan<byte> attribute, int wanted, out string name)
    {
        name = "";
        ReadOnlySpan<byte> value = default;
        var fields = new Fields(attribute);
        while (fields.Next())
        {
            if (fields.Number == AttributeName)
            {
                name = Encoding.UTF8.GetString(fields.Bytes);
            }
            else if (fields.Number == wanted)
            {
                value = fields.Bytes;
            }
        }
        return value;
    }

    private ref struct Fields(ReadOnlySpan<byte> data)
    {
        private readonly ReadOnlySpan<byte> data = data;
        private int position;

        public int Number { get; private set; }
        public ulong Value { get; private set; }

        /// <summary>Where <see cref="Bytes"/> starts.</summary>
        public int Start { get; private set; }
        public ReadOnlySpan<byte> Bytes { get; private set; }

        public bool Next()
        {
            if (position >= data.Length)
            {
                return false;
            }
            ulong key = ReadNumber();
            Number = (int)(key >> 3);
            Value = 0;
            int length = 0;
            switch (key & 7)
            {
                case 0: Value = ReadNumber(); break;
                case 1: length = 8; break;
                case 2: length = checked((int)ReadNumber()); break;
                case 5: length = 4; break;
                default: throw new InvalidDataException("That isn't an ONNX file.");
            }
            Start = position;
            Bytes = data.Slice(position, length);
            position += length;
            return true;
        }

        private ulong ReadNumber()
        {
            ulong number = 0;
            for (int shift = 0; shift < 64; shift += 7)
            {
                byte part = data[position++];
                number |= (ulong)(part & 0x7F) << shift;
                if (part < 0x80)
                {
                    return number;
                }
            }
            throw new InvalidDataException("That isn't an ONNX file.");
        }
    }
}

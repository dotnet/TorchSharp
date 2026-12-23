// Copyright (c) .NET Foundation and Contributors.  All Rights Reserved.  See LICENSE in the project root for license information.
#nullable enable
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace TorchSharp
{
    /// <summary>
    /// Where TorchSharp loads the libtorch native libraries from.
    /// </summary>
    /// <remarks>
    /// By default TorchSharp loads libtorch from the application folder or the NuGet packages it references. Setting
    /// <see cref="LibTorchDirectory"/> makes it load every libtorch library it finds in that folder instead (torch_cpu,
    /// torch_cuda and the CUDA libraries), and anything missing from it the usual way. The LibTorchSharp layer then
    /// links against the libraries already loaded. This lets an application ship the CPU build of libtorch and use a
    /// CUDA build installed later in a folder of its own, for example.
    /// Set it before the first use of <c>torch</c>: the first use loads libtorch, and it is not loaded again.
    /// This class has no static constructor and does not touch <c>torch</c>, so setting it loads nothing.
    /// </remarks>
    public static class NativeLibraryLocation
    {
        /// <summary>
        /// The folder to load libtorch from, or null (the default) to load it from the application or its packages.
        /// </summary>
        public static string? LibTorchDirectory { get; set; }

        /// <summary>
        /// The file names a native library can have on this platform, in the order they are tried.
        /// </summary>
        /// <param name="name">The library name TorchSharp loads, such as torch_cuda or cudnn_graph64_9.dll.</param>
        /// <returns>The candidate file names.</returns>
        internal static IEnumerable<string> FileNames(string name)
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) {
                if (!name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase))
                    yield return name + ".dll";
                yield return name;
                yield break;
            }

            var extension = RuntimeInformation.IsOSPlatform(OSPlatform.OSX) ? ".dylib" : ".so";
            if (name.IndexOf(extension, StringComparison.Ordinal) >= 0) {
                yield return name;
                yield break;
            }

            if (!name.StartsWith("lib", StringComparison.Ordinal))
                yield return "lib" + name + extension;
            yield return name + extension;
            yield return name;
        }
    }
}

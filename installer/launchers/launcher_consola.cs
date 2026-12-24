// installer/launchers/launcher_consola.cs
// ─── Launcher de consola do Portugal Narrator Pro ───────────────────────────
// Compilado por installer/build_installer.py para
// "Portugal Narrator Pro (consola).exe". Útil para ver o traceback quando a
// app não arranca: corre o main.py com o python.exe embutido e, se terminar
// com erro, espera por uma tecla antes de fechar a janela.
//
// C# 5 apenas (csc.exe do .NET Framework 4.x).

using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class Program
{
    private static int Main(string[] args)
    {
        string pasta = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        string python = Path.Combine(pasta, @"runtime\python.exe");
        string script = Path.Combine(pasta, "main.py");

        if (!File.Exists(python))
        {
            Console.Error.WriteLine("Não encontrei o motor Python desta instalação:");
            Console.Error.WriteLine("  " + python);
            Console.Error.WriteLine("Reinstala o Portugal Narrator Pro com o instalador.");
            Console.Error.WriteLine("Prime qualquer tecla para fechar...");
            Console.Read();
            return 1;
        }

        ProcessStartInfo psi = new ProcessStartInfo(python, Argumentos(script, args));
        psi.WorkingDirectory = pasta;
        psi.UseShellExecute = false;
        string caminho = Environment.GetEnvironmentVariable("PATH");
        psi.EnvironmentVariables["PATH"] =
            Path.Combine(pasta, "bin") + ";" + (caminho == null ? "" : caminho);

        Process processo = Process.Start(psi);
        processo.WaitForExit();
        int codigo = processo.ExitCode;

        if (codigo != 0)
        {
            Console.Error.WriteLine();
            Console.Error.WriteLine("A aplicação terminou com o código " + codigo + ".");
            Console.Error.WriteLine("Prime qualquer tecla para fechar...");
            Console.Read();
        }
        return codigo;
    }

    private static string Argumentos(string script, string[] args)
    {
        StringBuilder sb = new StringBuilder("\"" + script + "\"");
        foreach (string a in args)
        {
            sb.Append(' ');
            sb.Append('"');
            sb.Append(a.Replace("\"", "\\\""));
            sb.Append('"');
        }
        return sb.ToString();
    }
}

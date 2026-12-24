// installer/launchers/launcher_gui.cs
// ─── Launcher gráfico do Portugal Narrator Pro ──────────────────────────────
// Compilado por installer/build_installer.py para "Portugal Narrator Pro.exe".
// Faz o mesmo que o antigo .bat: usa o Python embutido (runtime\pythonw.exe),
// põe bin\ (ffmpeg) à frente do PATH e arranca o main.py sem janela de consola.
//
// C# 5 apenas (csc.exe do .NET Framework 4.x).

using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        string pasta = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        string python = Path.Combine(pasta, @"runtime\pythonw.exe");
        string script = Path.Combine(pasta, "main.py");

        if (!File.Exists(python))
        {
            MessageBox.Show(
                "Não encontrei o motor Python desta instalação:\n\n" + python +
                "\n\nReinstala o Portugal Narrator Pro com o instalador.",
                "Portugal Narrator Pro", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        try
        {
            ProcessStartInfo psi = new ProcessStartInfo(python, Argumentos(script, args));
            psi.WorkingDirectory = pasta;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            string caminho = Environment.GetEnvironmentVariable("PATH");
            psi.EnvironmentVariables["PATH"] =
                Path.Combine(pasta, "bin") + ";" + (caminho == null ? "" : caminho);
            Process.Start(psi);
        }
        catch (Exception erro)
        {
            MessageBox.Show(
                "Não foi possível arrancar a aplicação:\n\n" + erro.Message,
                "Portugal Narrator Pro", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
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

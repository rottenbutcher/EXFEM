"""EXFEM desktop launcher, installed by EXFEM-Setup.exe.

Starts the EXFEM GUI server with the installed Python and opens it in the browser.
If EXFEM is already running it only opens the browser. Settings (project folder,
port) are read from exfem.ini next to this file, written by the installer.
"""
import configparser
import os
import socket
import sys
import traceback
import urllib.request
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


def load_settings():
    cfg = configparser.ConfigParser(interpolation=None)     # values may contain %USERPROFILE%
    try:
        with open(os.path.join(HERE, "exfem.ini"), encoding="utf-8-sig") as f:
            cfg.read_file(f)
    except OSError:
        pass
    s = cfg["launcher"] if cfg.has_section("launcher") else {}
    default_dir = os.path.join(os.path.expanduser("~"), "Documents", "EXFEM")
    workdir = os.path.expandvars(os.path.expanduser(s.get("workdir", "").strip() or default_dir))
    try:
        port = int(s.get("port", "8765"))
    except ValueError:
        port = 8765
    return workdir, port


def exfem_running(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1.5) as r:
            return b"EXFEM" in r.read(65536)
    except Exception:  # noqa: BLE001
        return False


def port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW("EXFEM  (close this window to quit EXFEM)")
        except Exception:  # noqa: BLE001
            pass
    workdir, port = load_settings()
    if exfem_running(port):
        print("EXFEM is already running - opening it in the browser.")
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return
    for p in range(port, port + 50):                 # another program may hold the port
        if port_free(p):
            port = p
            break
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    print("=" * 64)
    print("  EXFEM")
    print(f"  Browser : http://127.0.0.1:{port}/")
    print(f"  Projects: {workdir}")
    print("  Keep this window open while you use EXFEM; close it to quit.")
    print("=" * 64)
    from gfem.gui.server import serve
    serve("127.0.0.1", port, workdir, open_browser=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print()
        print("EXFEM could not start. If libraries are missing, run 'Repair EXFEM' from the Start menu.")
        try:
            input("Press Enter to close this window...")
        except EOFError:
            pass
        sys.exit(1)

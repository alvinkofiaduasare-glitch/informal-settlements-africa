#!/usr/bin/env python3
"""Serve the Informal Settlements Atlas on this computer and the local network.

Usage:
    python3 serve.py [--port 8080] [--data PATH_TO_DATA_RELEASE] [--local-only]

The site is static. The data release (GeoTIFFs, GeoPackages, shapefiles) is served under
/download/, and any folder there can be fetched as a zip by adding .zip to its path,
for example /download/accra/vectors/shapefiles.zip.

Only the Python standard library is needed.

Author: Alvin Kofi Adu-Asare
License: MIT
"""

import argparse
import functools
import http.server
import io
import os
import socket
import socketserver
import sys
import urllib.parse
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script (webmap/)
SITE = os.path.join(HERE, "site")  # the static web site that is served


def lan_addresses():
    """Best guess at this computer's addresses on the local network."""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no data is sent: connecting a UDP socket only picks the network interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


# Serves the site, plus the data release under /download/ (with zips made on request).
class Handler(http.server.SimpleHTTPRequestHandler):
    data_dir = None

    # content types for the file kinds the atlas uses
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".css": "text/css",
        ".json": "application/json",
        ".geojson": "application/geo+json",
        ".svg": "image/svg+xml",
        ".tif": "image/tiff",
        ".gpkg": "application/geopackage+sqlite3",
        ".md": "text/markdown; charset=utf-8",
        ".csv": "text/csv; charset=utf-8",
    }

    # Map data and libraries may be cached for an hour; pages are always re-checked.
    def end_headers(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/data/") or path.startswith("/vendor/"):
            self.send_header("Cache-Control", "public, max-age=3600")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    # Map /download/... to the data release folder and refuse paths that climb out of it ("..").
    def translate_path(self, path):
        clean = urllib.parse.unquote(urllib.parse.urlparse(path).path)
        if clean.startswith("/download/") and self.data_dir:
            rel = os.path.normpath(clean[len("/download/") :]).lstrip("/")
            if rel.startswith(".."):
                return os.path.join(self.data_dir, "__forbidden__")
            return os.path.join(self.data_dir, rel)
        return super().translate_path(path)

    def do_GET(self):
        clean = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        if clean.startswith("/download/") and not self.data_dir:
            self.send_error(
                404,
                "The data release folder was not found. Start serve.py with --data.",
            )
            return
        # /download/<folder>.zip: zip that folder on the fly if it is inside the data release
        if clean.startswith("/download/") and clean.endswith(".zip"):
            folder = self.translate_path(self.path[:-4])
            real = os.path.realpath(folder)
            if os.path.isdir(real) and real.startswith(os.path.realpath(self.data_dir)):
                return self.send_zip(real)
        return super().do_GET()

    # Zip a folder in memory and send it as a download.
    def send_zip(self, folder):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            base = os.path.dirname(folder)
            for root, _, files in os.walk(folder):
                for f in sorted(files):
                    full = os.path.join(root, f)
                    z.write(full, os.path.relpath(full, base))
        data = buf.getvalue()
        name = os.path.basename(folder) + ".zip"
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(data)

    # one short line per request in the terminal
    def log_message(self, fmt, *args):
        sys.stderr.write("%s  %s\n" % (self.address_string(), fmt % args))


# several requests at once (map tiles load in parallel)
class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument(
        "--data",
        default=None,
        help="path to the data release folder (default: the first informal_settlements_data "
        "folder found next to the web map, next to the repository, or in outputs/)",
    )
    ap.add_argument(
        "--local-only",
        action="store_true",
        help="listen on this computer only, not the network",
    )
    a = ap.parse_args()

    # Find the data release: --data if given, else the usual places next to the repository.
    candidates = (
        [a.data]
        if a.data
        else [
            os.path.join(os.path.dirname(HERE), "informal_settlements_data"),
            os.path.join(
                os.path.dirname(os.path.dirname(HERE)), "informal_settlements_data"
            ),
            os.path.join(os.path.dirname(HERE), "outputs", "informal_settlements_data"),
        ]
    )
    data = next(
        (os.path.abspath(c) for c in candidates if os.path.isdir(c)),
        os.path.abspath(candidates[0]),
    )
    Handler.data_dir = data if os.path.isdir(data) else None
    host = "127.0.0.1" if a.local_only else "0.0.0.0"  # 0.0.0.0 = reachable from other computers on the network
    handler = functools.partial(Handler, directory=SITE)
    port = a.port
    # if the port is taken, try the next one (up to 20)
    for attempt in range(20):
        try:
            httpd = Server((host, port), handler)
            break
        except OSError:
            port += 1
    else:
        sys.exit("No free port found.")

    print("\nInformal Settlements Atlas is running.\n")
    print(f"  On this computer:      http://localhost:{port}")
    if not a.local_only:
        for ip in lan_addresses():
            print(f"  On the local network:  http://{ip}:{port}")
    print(
        f"\n  Data downloads:        {'served from ' + data if Handler.data_dir else 'not found, use --data PATH'}"
    )
    print(
        "\nOther people on the same Wi-Fi or office network can open the network address."
    )
    print(
        "If they cannot connect, allow incoming connections for Python in the firewall settings."
    )
    print("Press Ctrl+C to stop.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

"""Private, expiring invitations for one team. No account, password or user key is used."""

from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import tempfile
import time
from datetime import datetime, timezone, timedelta

from exchange import check, canonical, sha, send, receive
from plans import HERE, ASSETS, NAMES, recipe, layout_for

PROTOCOL = "svoi100-room-1"
TLS_NAME = "svoi100.invalid"
JOIN_SECONDS = 3600
IO_TIMEOUT = 3600
LOOPBACK = "127.0.0.1"
OVERLAY = ipaddress.IPv4Network("100.64.0.0/10")


def address(ip):
    value = ipaddress.IPv4Address(ip)
    check(
        isinstance(ip, str) and str(value) == ip and (ip == LOOPBACK or value in OVERLAY),
        "Only loopback or the private Tailscale IPv4 range is allowed",
    )
    return ip


def tailscale_ip():
    executable = shutil.which("tailscale")
    mac = Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale")
    if not executable and mac.exists():
        executable = str(mac)
    check(bool(executable), "Tailscale CLI недоступен. Укажите адрес из приложения через --ip 100.x.y.z")
    line = subprocess.check_output([executable, "ip", "-4"], timeout=10, text=True).strip().splitlines()
    check(len(line) == 1 and line[0] != LOOPBACK, "Tailscale IPv4 unavailable")
    return address(line[0])


def revision(name):
    check(name in NAMES, "Unknown profile")
    paths = [
        HERE / (mod + ".py")
        for mod in (
            "model",
            "cohort",
            "exchange",
            "training",
            "corpus",
            "plans",
            "run",
            "release",
            "invites",
            "room",
            "finish",
            "mini",
            "problems",
            "prepare",
            "checksums",
            "fetch",
        )
    ]
    paths.extend([HERE / "config" / (name + ".json"), ASSETS / "corpus.json", ASSETS / "tokenizer.json"])
    return sha(canonical({p.name: sha(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths}))


def server_context():
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, TLS_NAME)])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=10))
        .not_valid_after(now + timedelta(hours=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(TLS_NAME)]), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    raw = cert.public_bytes(serialization.Encoding.PEM)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.minimum_version = ssl.TLSVersion.TLSv1_3
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ephemeral.pem"
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(
                raw
                + key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
            )
        server.load_cert_chain(path)
    return server, raw.decode("ascii")


def validate(msg, now=None):
    now = time.time() if now is None else now
    check(
        isinstance(msg, dict)
        and set(msg)
        == {
            "protocol",
            "room",
            "rank",
            "size",
            "profile",
            "port",
            "ip",
            "until",
            "resume",
            "token",
            "cert",
            "version",
            "stop_at",
        },
        "Malformed invitation",
    )
    check(msg["protocol"] == PROTOCOL, "Incompatible protocol")
    for field in ("rank", "size", "port", "until", "resume", "stop_at"):
        check(type(msg[field]) is int, "Invalid invitation value")
    check(
        now < msg["until"] <= now + JOIN_SECONDS + 600,
        "Приглашение истекло или сбились часы. Получите новое.",
    )
    check(0 < msg["rank"] < msg["size"] <= 4 and 1024 <= msg["port"] <= 65535, "Invalid room")
    address(msg["ip"])
    check(isinstance(msg["room"], str) and re.fullmatch(r"[a-f0-9]{32}", msg["room"]), "Bad room ID")
    check(
        isinstance(msg["token"], str) and re.fullmatch(r"[a-f0-9]{64}", msg["token"]),
        "Invalid invitation",
    )
    check(
        isinstance(msg["cert"], str)
        and msg["cert"].count("BEGIN CERTIFICATE") == 1
        and len(msg["cert"]) < 3072,
        "Invalid certificate",
    )
    check(
        msg["profile"] in NAMES and msg["version"] == revision(msg["profile"]),
        "Разные версии проекта. Скачайте одинаковый коммит.",
    )
    r = recipe(msg["profile"])
    for field in ("resume", "stop_at"):
        index = msg[field]
        check(
            index == 0
            or (0 < index < r.steps and r.checkpoint_every and index % r.checkpoint_every == 0),
            "Invalid checkpoint",
        )
    check(msg["stop_at"] == 0 or msg["stop_at"] > msg["resume"], "Stop must follow resume")
    return msg


def load(path):
    check(path.is_file() and path.stat().st_size <= 8192, "Expected a small .svoi invitation file")
    return validate(json.loads(path.read_text(encoding="utf-8")))


def create_tickets(directory, ip, port, size, profile, resume, stop, cert):
    room = secrets.token_hex(16)
    until = int(time.time()) + JOIN_SECONDS
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    spec = dict(
        protocol=PROTOCOL,
        room=room,
        size=size,
        profile=profile,
        port=port,
        ip=address(ip),
        until=until,
        resume=resume,
        cert=cert,
        version=revision(profile),
        stop_at=stop,
    )
    result = {}
    for rank in range(1, size):
        entry = validate(dict(**spec, rank=rank, token=secrets.token_hex(32)))
        path = directory / f"peer-{rank}-{room[:8]}.svoi"
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(canonical(entry))
        result[rank] = (path, entry)
    return result


def authenticate(claim, tickets, connections):
    check(type(claim) is dict and set(claim) == {"room", "rank", "token", "channel"}, "Invalid claim")
    who = claim["rank"]
    channel = claim["channel"]
    check(type(who) is int and who in tickets and channel in ("up", "down"), "Invalid identity")
    entry = tickets[who][1]
    check((who, channel) not in connections and time.time() < entry["until"], "Slot no longer available")
    check(
        entry["room"] == claim["room"]
        and isinstance(claim["token"], str)
        and secrets.compare_digest(entry["token"], claim["token"]),
        "Bad invite",
    )
    return who, channel


def host(out, ip, port, profile, size, resume=0, stop_at=0, advertise=None):
    """Raise a listener only for admission. Discard all tickets and the TLS key afterwards."""
    from room import Network

    layout = layout_for(recipe(profile), size)
    check(port == 0 or 1024 <= port <= 65535, "Bad port")
    check(not advertise or ip == LOOPBACK, "Use --advertise only with a local forwarder")
    ctx, certificate = server_context()
    connections = {}
    tickets = {}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            if os.name != "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((address(ip), port))
            listener.listen(12)
            port = listener.getsockname()[1]
            tickets = create_tickets(
                out / "invitations", advertise or ip, port, size, profile, resume, stop_at, certificate
            )
            print(
                f"Принимаю подключения на порту {port}. Приглашения на 60 минут. Отправьте каждому только его файл.",
                flush=True,
            )
            print("Приватные файлы .svoi нельзя публиковать в GitHub.", flush=True)
            for i, (path, _) in tickets.items():
                print(f"  {i} · {layout.role(i)} · {path}", flush=True)
            deadline = time.monotonic() + JOIN_SECONDS
            while len(connections) < 2 * (size - 1):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("Не все участники успели подключиться")
                listener.settimeout(left)
                raw, _ = listener.accept()
                wrapped = None
                try:
                    raw.settimeout(12)
                    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    wrapped = ctx.wrap_socket(raw, server_side=True)
                    claim, _, _ = receive(wrapped, 0)
                    i, channel = authenticate(claim, tickets, connections)
                    send(wrapped, {"accepted": channel, "rank": i}, b"")
                    wrapped.settimeout(IO_TIMEOUT)
                    connections[i, channel] = wrapped
                    if (i, "up") in connections and (i, "down") in connections:
                        print("Подключён участник", i, layout.role(i), flush=True)
                except (ValueError, TypeError, KeyError, AttributeError, OSError, RecursionError):
                    if wrapped:
                        wrapped.close()
                    raw.close()
                    print("Соединение отклонено. Ожидание продолжается.", flush=True)
        return Network(
            0,
            layout,
            connections,
            profile,
            "loopback" if not advertise and ip == LOOPBACK else "overlay",
        )
    except BaseException:
        for c in connections.values():
            c.close()
        raise
    finally:
        for path, _ in tickets.values():
            path.unlink(missing_ok=True)


def guest(msg, override=None):
    from room import Network

    validate(msg)
    r = recipe(msg["profile"])
    layout = layout_for(r, msg["size"])
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_verify_locations(cadata=msg["cert"])
    ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    pinned = ssl.PEM_cert_to_DER_cert(msg["cert"])
    ip = address(override or msg["ip"])
    sockets = {}
    try:
        for channel in ("up", "down"):
            with socket.create_connection((ip, msg["port"]), timeout=20) as raw:
                raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s = ctx.wrap_socket(raw, server_hostname=TLS_NAME)
                sockets[0, channel] = s
                check(
                    secrets.compare_digest(s.getpeercert(binary_form=True), pinned),
                    "Wrong TLS certificate",
                )
                claim = dict(room=msg["room"], rank=msg["rank"], token=msg["token"], channel=channel)
                send(s, claim, b"")
                ack, _, _ = receive(s, 0)
                check(ack == dict(accepted=channel, rank=msg["rank"]), "Invite not accepted")
                s.settimeout(IO_TIMEOUT)
        print("Подключение подтверждено. Жду общий старт.", flush=True)
        return Network(
            msg["rank"], layout, sockets, msg["profile"], "loopback" if ip == LOOPBACK else "overlay"
        )
    except BaseException:
        for s in sockets.values():
            s.close()
        raise

"""Each peer computes its own update. Rank 0 forwards bounded frames over a TLS star.

Each TLS connection has one writing direction after admission. The two directions
can progress concurrently without sharing an SSLSocket between SSL read and write.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time

from exchange import check, send, receive, wire_size
from plans import recipe
from model import counts


class Network:
    def __init__(self, rank, layout, connections, profile, route):
        self.rank = rank
        self.layout = layout
        self.sockets = connections
        r = recipe(profile)
        self.private_bytes = wire_size(counts(r.model)["expert"], r.codec)
        self.route = route
        self.pool = ThreadPoolExecutor(max_workers=2 * layout.n)
        self.rx = self.tx = 0
        self.seq = 0
        self.relay_time = 0.0
        self.simulation = None

    def shape(self, mbps, rtt_ms):
        """Pace a local, two-rank demo at the application layer, in both directions."""
        check(self.route == "loopback" and self.layout.n == 2, "Network simulation is local only")
        check((mbps == 0 or 1 <= mbps <= 10000) and 0 <= rtt_ms <= 5000, "Invalid link parameters")
        self.simulation = {"mbps": mbps, "rtt_ms": rtt_ms}
        self.route = "loopback-shaped"

    def transmit(self, sock, meta, payload, first=True):
        limit = 0
        if self.simulation:
            if first:
                time.sleep(self.simulation["rtt_ms"] / 2000)
            limit = self.simulation["mbps"]
        return send(sock, meta, payload, limit)

    def close(self):
        for sock in self.sockets.values():
            try:
                import socket

                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def gather(self, phase, parent, step, data, common=b"", expert=b""):
        """All ranks receive each rank's metadata and common payload in rank order.

        Private FFN payloads, if any, are delivered to members of the same role.
        The host also sees transit bytes, so all participants must trust the host.
        """
        start = time.perf_counter()
        seq = self.seq
        self.seq += 1
        g = self.layout
        me = self.rank
        nr = g.n
        prefix = dict(seq=seq, phase=phase, parent=parent, step=step)
        rows = [None] * nr
        rows[me] = (data, common, expert)

        def private_size(i, dest):
            if not common or len(g.members(g.role(i))) == 1:
                return 0
            return self.private_bytes if dest == 0 or g.role(dest) == g.role(i) else 0

        check(len(expert) == private_size(me, 0), "Unexpected FFN size")

        def outgoing(i, dest):
            obj, block, ffn = rows[i]
            part = ffn if private_size(i, dest) else b""
            check(len(part) == private_size(i, dest), "Bad private data")
            return self.transmit(
                self.sockets[(0, "up") if me else (dest, "down")],
                dict(prefix, src=i, dst=dest, value=obj),
                block + part,
            )

        def incoming(i):
            stream = self.sockets[(0, "down") if me else (i, "up")]
            header, raw, size = receive(stream, len(common) + private_size(i, me))
            check(
                header == dict(prefix, src=i, dst=me, value=header["value"]),
                "Out-of-order frame or incompatible room",
            )
            return (header["value"], raw[: len(common)], raw[len(common) :]), size

        if me:
            future = self.pool.submit(outgoing, me, 0)
            for i in range(nr):
                if i != me:
                    rows[i], received = incoming(i)
                    self.rx += received
            self.tx += future.result()
        else:
            clients = range(1, nr)
            sends = [self.pool.submit(outgoing, 0, i) for i in clients]
            reads = [self.pool.submit(incoming, i) for i in clients]
            for i, future in zip(clients, reads):
                rows[i], size = future.result()
                self.rx += size
            self.tx += sum(task.result() for task in sends)
            if nr > 2:

                def forward(dest):
                    return sum(outgoing(i, dest) for i in clients if i != dest)

                transfers = [self.pool.submit(forward, dest) for dest in clients]
                self.tx += sum(job.result() for job in transfers)
            for i in clients:
                if g.role(i) != g.role(0):
                    rows[i] = (rows[i][0], rows[i][1], b"")
        self.relay_time += time.perf_counter() - start
        return rows

    def export_math(self, root, expected, id_):
        """One-way transfer of the second expert. Shape and length come from local tensors."""
        from exchange import flatten, install, params_hash
        from safetensors.torch import load_file
        from training import save_tensor
        import torch
        import numpy as np

        source = self.layout.members("math")[0]
        if self.rank not in (0, source):
            return 0
        weights = load_file(str(root / "expert.safetensors"))
        n = sum(p.numel() for p in weights.values())
        chunk = 1024 * 1024
        if self.rank == source:
            check(params_hash(weights) == expected, "Unexpected local expert")
            vec = flatten(weights).numpy()
        else:
            vec = np.empty(n, dtype="<f4")
        total = 0
        for offset in range(0, n, chunk):
            end = min(n, offset + chunk)
            frame = dict(phase="publish-math", tip=id_, start=offset, end=end)
            if self.rank == source:
                total += self.transmit(
                    self.sockets[0, "up"],
                    frame,
                    vec[offset:end].astype("<f4", copy=False).tobytes(),
                    first=offset == 0,
                )
            else:
                meta, raw, size = receive(self.sockets[source, "up"], (end - offset) * 4)
                check(meta == frame, "Incorrect export frame")
                vec[offset:end] = np.frombuffer(raw, dtype="<f4")
                total += size
        if self.rank == 0:
            check(bool(np.isfinite(vec).all()), "Non-finite expert")
            install(weights, torch.from_numpy(vec))
            check(params_hash(weights) == expected, "Expert does not match the final block")
            save_tensor(root / "math-received.safetensors", weights)
        return total

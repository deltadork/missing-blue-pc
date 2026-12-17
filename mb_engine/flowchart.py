"""Authentic PS2 3D Flowchart (3D MAP) reader & renderer using AQDATA[20] sub[27]."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pygame

from .image import decode_tim2
from .iso import PfwArchive
from .lzss import decompress_pfw3
from .script import parse_script, read_u16

# Exact 98 block names from SLPS_250.51 @ 0x195e08 (a0_bit = 1..98)
BLOCK_NAMES: Tuple[str, ...] = (
    "01A", "02A", "02B", "03A", "03B",
    "04A", "04B", "04C", "04D",
    "05A", "05B", "05C",
    "06A", "06B", "06C", "06D",
    "07A", "07B", "07C", "07D",
    "08A", "08B", "08C", "08D",
    "09A", "09B", "09C", "09D", "09E", "09F",
    "10A", "10B", "10C", "10D", "10E", "10F",
    "11A", "11B", "11C", "11D", "11E", "11F",
    "12A", "12B", "12C", "12D", "12E", "12F",
    "13A", "13B", "13C", "13D", "13E", "13F",
    "14A", "14B", "14C", "14D", "14E", "14F",
    "15A", "15C", "15D", "15E", "15F",
    "16A", "16C", "16D", "16E", "16F",
    "17B", "17C", "17D", "17E", "17F",
    "18A", "18B", "18C", "18D", "18E", "18F",
    "19A", "19B", "19C", "19D", "19E", "19F",
    "20A", "20B", "20D", "20E", "20F",
    "21A", "21D", "21E", "21F",
    "20C", "22D",
)


@dataclass
class FlowNode:
    """A single 3D cube node from AQDATA[20] sub[27] entry[2..99]."""
    idx: int
    scene_no: int
    node_type: int
    pos_3d: Tuple[float, float, float]  # PS2 (x, y, z)
    script_id: int = -1
    pc: int = 0


@dataclass
class FlowPipe:
    """A 3D pipe/connector segment from AQDATA[20] sub[27]."""
    p0: Tuple[float, float, float]
    p1: Tuple[float, float, float]
    pipe_type: int


@dataclass
class FlowBlock:
    """One of the 98 macro flowchart blocks (01A..22D) from AQDATA[20] sub[27] entry[0]."""
    block_idx: int  # 0..97
    a0_bit: int     # 1..98
    label: str
    pos_2d: Tuple[float, float]  # PS2 Macro (x, z)
    uv_rect: Tuple[int, int, int, int]  # (u_num, v_num, u_let, v_let) in AQDATA[20] y+448
    script_id: int = -1
    entry_pc: int = 0
    end_pc: int = 0
    e0_flags: List[int] = field(default_factory=list)
    nodes: List[FlowNode] = field(default_factory=list)
    pipes: List[FlowPipe] = field(default_factory=list)


@dataclass
class FlowchartData:
    """Exact PS2 Macro & Detailed 3D Flowchart database."""
    blocks: List[FlowBlock]
    macro_edges: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    total_e0_flags: int


def _rot_pipe_vec(v: Tuple[float, float, float], rot: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Apply PS2 pipe Euler rotation Ry(r0) * Rx(r1) * Rz(r2) to a local arm vector."""
    x, y, z = v
    r0, r1, r2 = (math.radians(rot[0]), math.radians(rot[1]), math.radians(rot[2]))
    # 1. Rz(r2) first so vertical pipes with r2=±90 align to Y before Y/X turns
    c2, s2 = math.cos(r2), math.sin(r2)
    x, y = x * c2 - y * s2, x * s2 + y * c2
    # 2. Rx(r1)
    c1, s1 = math.cos(r1), math.sin(r1)
    y, z = y * c1 - z * s1, y * s1 + z * c1
    # 3. Ry(r0)
    c0, s0 = math.cos(r0), math.sin(r0)
    x, z = x * c0 + z * s0, -x * s0 + z * c0
    return (x, y, z)


def _parse_3d_pipe(pos: Tuple[float, float, float], rot: Tuple[float, float, float], length: float, ptype: int) -> List[FlowPipe]:
    """Convert an AQDATA[20] sub[27] 3D pipe record into exact 3D line segments."""
    x, y, z = pos
    if ptype == 4:
        # Straight pipe centered at pos with half-length = length
        d = _rot_pipe_vec((length, 0.0, 0.0), rot)
        return [FlowPipe((x - d[0], y - d[1], z - d[2]), (x + d[0], y + d[1], z + d[2]), ptype)]

    if ptype == 5:
        # 90-degree L-elbow: base arms (-X, -Z)
        base_arms = ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    elif ptype == 6:
        # T-junction: base arms (-X, +X, +Z)
        base_arms = ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    elif ptype == 7:
        # 4-way cross: base arms (-X, +X, -Z, +Z)
        base_arms = ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    elif ptype in (8, 9):
        # 5/6-way vertical junction
        base_arms = (
            (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, -1.0), (0.0, 0.0, 1.0),
        )
    else:
        return []

    segs: List[FlowPipe] = []
    for arm in base_arms:
        d = _rot_pipe_vec(arm, rot)
        segs.append(FlowPipe((x, y, z), (x + d[0], y + d[1], z + d[2]), ptype))
    return segs


def build_flowchart_data(exe_arc: PfwArchive, data_arc: PfwArchive) -> FlowchartData:
    """Load the exact PS2 2D/3D flowchart from AQDATA[20] sub[27] and map PCs from AQEXE[0..20]."""
    # 1. Scan AQEXE[0..20] to map a0_bit -> (script_id, entry_pc, end_pc) and e0_flag -> (script_id, pc)
    a0_map: Dict[int, Tuple[int, int, int]] = {}
    e0_map: Dict[int, Tuple[int, int]] = {}
    script_count = min(21, len(exe_arc))
    for sid in range(script_count):
        raw = decompress_pfw3(exe_arc.read_raw(sid))
        insns = parse_script(raw)
        a0_positions: List[Tuple[int, int]] = []
        for ins in insns:
            if ins.opcode == 0x03:
                addr = read_u16(ins.raw_args, 0)
                bit = read_u16(ins.raw_args, 2)
                if addr == 0x03A0:
                    a0_positions.append((ins.offset, bit))
                elif addr == 0x01E0:
                    e0_map.setdefault(bit, (sid, ins.offset))
        for i, (off, bit) in enumerate(a0_positions):
            end_off = a0_positions[i + 1][0] if i + 1 < len(a0_positions) else len(raw)
            a0_map[bit] = (sid, off, end_off)

    # 2. Extract AQDATA[20] sub[27]
    dec20 = decompress_pfw3(data_arc.read_raw(20))
    hdr = struct.unpack_from("<36I", dec20, 0)
    sub27_off = hdr[27] * 4
    sub27_end = hdr[28] * 4
    blob = dec20[sub27_off:sub27_end]

    first_off = struct.unpack_from("<I", blob, 0)[0]
    cnt = first_off // 4
    offs = struct.unpack_from(f"<{cnt}I", blob, 0)

    # entry[0]: Macro 2D Map (98 blocks, 106 edges)
    d0 = blob[offs[0] : offs[1]]
    n_blocks, n_macro_edges = struct.unpack_from("<HH", d0, 0)

    # entry[1]: Plate glyph UV coords (8 bytes per block)
    uv_blob = blob[offs[1] : offs[2]]

    blocks: List[FlowBlock] = []
    all_e0: Set[int] = set()
    for bi in range(n_blocks):
        rec = d0[32 + bi * 32 : 64 + bi * 32]
        u0, _u1 = struct.unpack_from("<HH", rec, 0)
        x, _y, z = struct.unpack_from("<3f", rec, 4)
        uv = struct.unpack_from("<4H", uv_blob, bi * 8) if (bi + 1) * 8 <= len(uv_blob) else (0, 0, 144, 0)
        label = BLOCK_NAMES[bi] if bi < len(BLOCK_NAMES) else f"{bi + 1:02d}A"
        sid, epc, endpc = a0_map.get(u0, (-1, 0, 0))

        # Parse this block's exact 3D cube & pipe map from entry[2 + bi]
        nodes: List[FlowNode] = []
        pipes: List[FlowPipe] = []
        e0_flags: List[int] = []
        eidx = 2 + bi
        if eidx + 1 < cnt:
            dm = blob[offs[eidx] : offs[eidx + 1]]
            nn, ne = struct.unpack_from("<HH", dm, 0)
            for ni in range(nn):
                nrec = dm[32 + ni * 32 : 64 + ni * 32]
                nu0, nu1 = struct.unpack_from("<HH", nrec, 0)
                nx, ny, nz = struct.unpack_from("<3f", nrec, 4)
                nsid, npc = e0_map.get(nu0, (sid, epc))
                # Map PS2 (x, y, z) -> viewer (x, z_progress_up, y_depth)
                nodes.append(
                    FlowNode(
                        idx=ni,
                        scene_no=nu0,
                        node_type=nu1,
                        pos_3d=(nx, ny, nz),
                        script_id=nsid,
                        pc=npc,
                    )
                )
                if nu0 > 0:
                    e0_flags.append(nu0)
                    all_e0.add(nu0)

            eb = 32 + nn * 32
            for ei in range(ne):
                erec = dm[eb + ei * 32 : eb + (ei + 1) * 32]
                _eu0, eu1 = struct.unpack_from("<HH", erec, 0)
                ex, ey, ez = struct.unpack_from("<3f", erec, 4)
                r0, r1, r2, elen = struct.unpack_from("<4f", erec, 16)
                pipes.extend(_parse_3d_pipe((ex, ey, ez), (r0, r1, r2), elen, eu1))

        blocks.append(
            FlowBlock(
                block_idx=bi,
                a0_bit=u0,
                label=label,
                pos_2d=(x, z),
                uv_rect=uv,
                script_id=sid,
                entry_pc=epc,
                end_pc=endpc,
                e0_flags=e0_flags,
                nodes=nodes,
                pipes=pipes,
            )
        )

    # Parse exact Macro edges from entry[0]
    macro_edges: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    eb0 = 32 + n_blocks * 32
    for ei in range(n_macro_edges):
        erec = d0[eb0 + ei * 32 : eb0 + (ei + 1) * 32]
        ex, _ey, ez = struct.unpack_from("<3f", erec, 4)
        rot_deg, _r1, _r2, elen = struct.unpack_from("<4f", erec, 16)
        rad = math.radians(rot_deg)
        dist = elen * 2.5
        ex2 = ex + math.cos(rad) * dist
        ez2 = ez - math.sin(rad) * dist
        macro_edges.append(((ex, ez), (ex2, ez2)))

    return FlowchartData(blocks=blocks, macro_edges=macro_edges, total_e0_flags=max(1, len(all_e0)))


def _rgba_to_surface(rgba: np.ndarray) -> pygame.Surface:
    h, w, _ = rgba.shape
    return pygame.image.frombuffer(rgba.tobytes(), (w, h), "RGBA").convert_alpha()


class FlowchartAssets:
    """Sliced OG PS2 HUD panels, digits, and block plate glyphs from AQDATA[20]."""

    def __init__(self, data_arc: PfwArchive):
        self.route_panel: Optional[pygame.Surface] = None
        self.block_panel: Optional[pygame.Surface] = None
        self.scene_panel: Optional[pygame.Surface] = None
        self.digits: List[pygame.Surface] = []
        self.tm2: Optional[np.ndarray] = None
        self._plate_cache: Dict[Tuple[int, int, int, int, str], pygame.Surface] = {}

        try:
            dec20 = decompress_pfw3(data_arc.read_raw(20))
            t = dec20.find(b"TIM2")
            if t >= 0:
                tm2 = decode_tim2(dec20[t:])
                self.tm2 = tm2
                self.route_panel = _rgba_to_surface(np.ascontiguousarray(tm2[286:339, 25:224]))
                self.block_panel = _rgba_to_surface(np.ascontiguousarray(tm2[352:417, 30:224]))
                self.scene_panel = _rgba_to_surface(np.ascontiguousarray(tm2[288:340, 451:640]))
                for d in range(10):
                    x0 = 480 + d * 16
                    self.digits.append(_rgba_to_surface(np.ascontiguousarray(tm2[111:128, x0 : x0 + 12])))
        except Exception:
            pass

    def get_plate_surface(self, uv: Tuple[int, int, int, int], style: str) -> Optional[pygame.Surface]:
        """Compose the authentic AQDATA[20] 01A..22D plate graphic tinted red/yellow."""
        key = (*uv, style)
        if key in self._plate_cache:
            return self._plate_cache[key]
        if self.tm2 is None:
            return None
        u_num, v_num, u_let, v_let = uv
        y_num = 448 + v_num
        y_let = 448 + v_let
        if y_num + 48 > self.tm2.shape[0] or u_num + 48 > self.tm2.shape[1]:
            return None
        if y_let + 48 > self.tm2.shape[0] or u_let + 32 > self.tm2.shape[1]:
            return None

        # Combine 48x48 number tile + 32x48 letter tile -> 80x48 grayscale glyph mask
        num_tile = self.tm2[y_num : y_num + 48, u_num : u_num + 48, 0].astype(np.float32) / 255.0
        let_tile = self.tm2[y_let : y_let + 48, u_let : u_let + 32, 0].astype(np.float32) / 255.0
        mask = np.concatenate([num_tile, let_tile], axis=1)  # (48, 80)

        # Tint to OG PS2 red (current) or yellow (visited/selected)
        out = np.zeros((48, 80, 4), dtype=np.uint8)
        if style == "red":
            bg = np.array([215.0, 12.0, 12.0])
            fg = np.array([255.0, 48.0, 48.0])
        else:
            bg = np.array([240.0, 188.0, 0.0])
            fg = np.array([255.0, 244.0, 40.0])
        t = np.clip((mask - 0.52) / 0.48, 0.0, 1.0)[:, :, None]
        rgb = bg * (1.0 - t) + fg * t
        out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        out[:, :, 3] = 255
        surf = _rgba_to_surface(out)
        self._plate_cache[key] = surf
        return surf


_CUBE_VERTS = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    dtype=np.float32,
)

_CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

_CUBE_FACES = (
    (0, 1, 2, 3), (4, 5, 6, 7),
    (0, 1, 5, 4), (2, 3, 7, 6),
    (1, 2, 6, 5), (0, 3, 7, 4),
)

_START_PRISM_VERTS = np.array(
    [
        [-1.0, -1.0, 1.1], [1.0, -1.0, 1.1], [1.0, 1.0, 1.1], [-1.0, 1.0, 1.1],
        [-1.0, -1.0, -0.5], [1.0, -1.0, -0.5], [1.0, 1.0, -0.5], [-1.0, 1.0, -0.5],
        [0.0, -1.0, -2.0], [0.0, 1.0, -2.0],
    ],
    dtype=np.float32,
)

_START_PRISM_FACES = (
    (0, 1, 2, 3),
    (0, 4, 8, 5, 1),
    (3, 2, 6, 9, 7),
    (0, 3, 7, 4),
    (1, 5, 6, 2),
    (4, 7, 9, 8),
    (5, 8, 9, 6),
)


class FlowchartViewer:
    """Interactive OG PS2 2D Macro & 3D Detailed Flowchart viewer with PC mouse controls."""

    def __init__(self, data: FlowchartData, assets: FlowchartAssets):
        self.data = data
        self.assets = assets

        self.submode: str = "macro"
        self.selected_block: int = 0
        self.selected_node: int = 0
        self.current_block: int = 0
        self.current_node: int = 0

        # Detailed 3D camera
        self.cam_target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.cam_goal = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.yaw: float = -0.58
        self.pitch: float = 0.44
        self.dist: float = 15.0

        # Macro 2D camera (PS2 x, z plane)
        self.macro_cam = np.array([0.0, 0.0], dtype=np.float64)
        self.macro_goal = np.array([0.0, 0.0], dtype=np.float64)
        self.macro_zoom: float = 52.0  # pixels per PS2 world unit

        self.drag_btn: Optional[int] = None
        self.drag_moved: float = 0.0
        self.last_mouse: Tuple[int, int] = (0, 0)

        self.hit_rects: List[Tuple[int, pygame.Rect]] = []
        self.home_rect: Optional[pygame.Rect] = None
        self.exit_rect: Optional[pygame.Rect] = None

    def is_block_unlocked(self, blk_idx: int, visited_a0: Set[int], visited_e0: Set[int]) -> bool:
        if blk_idx == self.current_block:
            return True
        blk = self.data.blocks[blk_idx]
        if blk.a0_bit in visited_a0:
            return True
        return any(f in visited_e0 for f in blk.e0_flags)

    def is_node_unlocked(self, blk_idx: int, node_idx: int, visited_e0: Set[int]) -> bool:
        if blk_idx == self.current_block and node_idx == self.current_node:
            return True
        blk = self.data.blocks[blk_idx]
        nd = blk.nodes[node_idx]
        return nd.scene_no in visited_e0

    def sync_to_vm(self, script_id: int, pc: int, current_ram_e0: Optional[Set[int]] = None) -> None:
        best_b = 0
        best_n = 0
        for bi, blk in enumerate(self.data.blocks):
            if blk.script_id == script_id and blk.entry_pc <= pc < blk.end_pc:
                best_b = bi
                best_pc = -1
                for ni, nd in enumerate(blk.nodes):
                    if nd.script_id != script_id or nd.pc > pc:
                        continue
                    if current_ram_e0 is not None and nd.scene_no not in current_ram_e0:
                        continue
                    if nd.pc >= best_pc:
                        best_pc = nd.pc
                        best_n = ni
                break
        self.current_block = best_b
        self.current_node = best_n
        self.selected_block = best_b
        self.selected_node = best_n
        self.reset_camera()

    def reset_camera(self) -> None:
        if not self.data.blocks:
            return
        blk = self.data.blocks[self.selected_block]
        self.macro_goal = np.array(blk.pos_2d, dtype=np.float64)
        self.macro_cam = self.macro_goal.copy()
        self.macro_zoom = 52.0

        if blk.nodes:
            nd = blk.nodes[min(self.selected_node, len(blk.nodes) - 1)]
            self.cam_goal = np.array(nd.pos_3d, dtype=np.float64)
        else:
            self.cam_goal = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.cam_target = self.cam_goal.copy()
        self.yaw = -0.58
        self.pitch = 0.44
        self.dist = 15.0

    def enter_detail(self, block_idx: Optional[int] = None) -> None:
        if block_idx is not None and 0 <= block_idx < len(self.data.blocks):
            self.selected_block = block_idx
        self.submode = "detail"
        blk = self.data.blocks[self.selected_block]
        if self.selected_block == self.current_block:
            self.selected_node = self.current_node
        else:
            self.selected_node = min(self.selected_node, max(0, len(blk.nodes) - 1))
        if blk.nodes:
            self.cam_goal = np.array(blk.nodes[self.selected_node].pos_3d, dtype=np.float64)
            self.cam_target = self.cam_goal.copy()

    def exit_detail(self) -> None:
        self.submode = "macro"
        if self.data.blocks:
            self.macro_goal = np.array(self.data.blocks[self.selected_block].pos_2d, dtype=np.float64)

    def update(self, dt: float) -> None:
        alpha = min(1.0, dt * 10.0)
        self.cam_target += (self.cam_goal - self.cam_target) * alpha
        self.macro_cam += (self.macro_goal - self.macro_cam) * alpha

    def handle_mouse_down(self, btn: int, pos: Tuple[int, int]) -> None:
        if btn in (1, 3):
            self.drag_btn = btn
            self.drag_moved = 0.0
            self.last_mouse = pos

    def handle_mouse_motion(self, pos: Tuple[int, int], vp: pygame.Rect) -> None:
        if self.drag_btn is None:
            return
        dx = pos[0] - self.last_mouse[0]
        dy = pos[1] - self.last_mouse[1]
        self.last_mouse = pos
        self.drag_moved += abs(dx) + abs(dy)

        scale_w = max(1, vp.w)
        if self.submode == "detail":
            if self.drag_btn == 1:
                sens = self.dist / scale_w * 1.35
                cy, sy = math.cos(self.yaw), math.sin(self.yaw)
                cp, sp = math.cos(self.pitch), math.sin(self.pitch)
                right = np.array([cy, 0.0, -sy], dtype=np.float64)
                up = np.array([-sy * sp, -cp, -cy * sp], dtype=np.float64)
                self.cam_goal -= right * (dx * sens)
                self.cam_goal += up * (dy * sens)
                self.cam_target = self.cam_goal.copy()
            elif self.drag_btn == 3:
                self.yaw += dx * 0.0075
                self.pitch = max(-1.25, min(1.25, self.pitch + dy * 0.0075))

    def handle_mouse_up(
        self,
        btn: int,
        pos: Tuple[int, int],
        visited_a0: Set[int],
        visited_e0: Set[int],
    ) -> Optional[str]:
        was_click = self.drag_btn == btn and self.drag_moved < 7.0
        if self.drag_btn == btn:
            self.drag_btn = None
        if not was_click:
            return None

        if btn == 3:
            return "back"

        if btn == 1:
            if self.home_rect and self.home_rect.collidepoint(pos):
                self.reset_camera()
                return None
            if self.exit_rect and self.exit_rect.collidepoint(pos):
                return "exit"

            for idx, rect in reversed(self.hit_rects):
                if rect.collidepoint(pos):
                    if self.submode == "macro":
                        if not self.is_block_unlocked(idx, visited_a0, visited_e0):
                            return "locked"
                        if idx == self.selected_block:
                            self.enter_detail(idx)
                            return "enter_detail"
                        self.selected_block = idx
                        self.selected_node = 0
                        self.macro_goal = np.array(self.data.blocks[idx].pos_2d, dtype=np.float64)
                        return "select"
                    else:
                        if not self.is_node_unlocked(self.selected_block, idx, visited_e0):
                            return "locked"
                        if idx == self.selected_node:
                            return "jump_node"
                        self.selected_node = idx
                        blk = self.data.blocks[self.selected_block]
                        self.cam_goal = np.array(blk.nodes[idx].pos_3d, dtype=np.float64)
                        return "select"
        return None

    def handle_wheel(self, y: int) -> None:
        if self.submode == "macro":
            factor = 1.15 if y > 0 else 0.87
            self.macro_zoom = max(20.0, min(90.0, self.macro_zoom * factor))
        else:
            factor = 0.88 if y > 0 else 1.14
            self.dist = max(5.5, min(55.0, self.dist * factor))

    def step_selection(self, dx: int, dy: int, visited_a0: Set[int], visited_e0: Set[int]) -> bool:
        if self.submode == "macro" and self.data.blocks:
            cur = self.data.blocks[self.selected_block]
            best_i = self.selected_block
            best_score = 1e9
            for i, blk in enumerate(self.data.blocks):
                if i == self.selected_block or not self.is_block_unlocked(i, visited_a0, visited_e0):
                    continue
                vx = blk.pos_2d[0] - cur.pos_2d[0]
                vz = blk.pos_2d[1] - cur.pos_2d[1]
                dot = vx * dx - vz * dy
                if dot <= 0.1:
                    continue
                dist2 = vx * vx + vz * vz
                if dist2 < best_score:
                    best_score = dist2
                    best_i = i
            if best_i != self.selected_block:
                self.selected_block = best_i
                self.selected_node = 0
                self.macro_goal = np.array(self.data.blocks[best_i].pos_2d, dtype=np.float64)
                return True
            return False
        elif self.submode == "detail" and self.data.blocks:
            blk = self.data.blocks[self.selected_block]
            if not blk.nodes:
                return False
            cur = blk.nodes[self.selected_node]
            best_i = self.selected_node
            best_d = 1e9
            for i, nd in enumerate(blk.nodes):
                if i == self.selected_node or not self.is_node_unlocked(self.selected_block, i, visited_e0):
                    continue
                vx = nd.pos_3d[0] - cur.pos_3d[0]
                vz = nd.pos_3d[2] - cur.pos_3d[2]
                dot = vx * dx - vz * dy
                if dot <= 0.1:
                    continue
                d = vx * vx + vz * vz + (nd.pos_3d[1] - cur.pos_3d[1]) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i != self.selected_node:
                self.selected_node = best_i
                self.cam_goal = np.array(blk.nodes[best_i].pos_3d, dtype=np.float64)
                return True
            return False
        return False

    def _project_points(
        self,
        pts: np.ndarray,
        target: np.ndarray,
        yaw: float,
        pitch: float,
        dist: float,
        vp: pygame.Rect,
        fov_scale: float = 1.35,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - target
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # Rotate around Y (yaw) and X (pitch); PS2 +Y is downward on screen
        x1 = rel[:, 0] * cy - rel[:, 2] * sy
        z1 = rel[:, 0] * sy + rel[:, 2] * cy
        y1 = -rel[:, 1]

        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp + dist

        focal = vp.h * fov_scale
        safe_z = np.maximum(0.4, z2)
        sx = vp.centerx + (x1 / safe_z) * focal
        sy_scr = vp.centery - (y2 / safe_z) * focal
        return np.stack([sx, sy_scr], axis=1), z2

    def draw(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        visited_a0: Set[int],
        visited_e0: Set[int],
        play_seconds: float,
        font_fn,
        tick_ms: int,
        current_ram_e0: Optional[Set[int]] = None,
    ) -> None:
        screen.fill((0, 0, 0), vp)
        self.hit_rects.clear()
        self.home_rect = None
        self.exit_rect = None

        if not self.data.blocks:
            return

        if self.submode == "macro":
            self._draw_macro(screen, vp, visited_a0, visited_e0, play_seconds, font_fn)
        else:
            self._draw_detail(
                screen,
                vp,
                visited_e0,
                current_ram_e0 if current_ram_e0 is not None else visited_e0,
                play_seconds,
                font_fn,
                tick_ms,
            )

    def _draw_bitmap_digits(
        self,
        screen: pygame.Surface,
        text: str,
        right_x: int,
        y: int,
        sx: float,
        sy: float,
        font_fn,
    ) -> None:
        if len(self.assets.digits) == 10:
            dw = max(5, int(round(8.5 * sx)))
            dh = max(10, int(round(16.0 * sy)))
            x = right_x
            for ch in reversed(text):
                if "0" <= ch <= "9":
                    x -= dw
                    dg = pygame.transform.smoothscale(self.assets.digits[ord(ch) - 48], (dw, dh))
                    screen.blit(dg, (x, y))
                else:
                    x -= max(4, int(round(7 * sx)))
        else:
            f = font_fn(max(13, int(round(16 * sy))), bold=True)
            s = f.render(text, True, (245, 250, 255))
            screen.blit(s, (right_x - s.get_width(), y))

    def _draw_play_time_slots(
        self,
        screen: pygame.Surface,
        play_seconds: float,
        px: int,
        pw: int,
        y: int,
        sx: float,
        sy: float,
        font_fn,
        is_scene_panel: bool = False,
    ) -> None:
        total = max(0, int(play_seconds))
        h = total // 3600
        m = (total % 3600) // 60
        s = total % 60
        if is_scene_panel:
            c1_x = px + int(round(pw * (140.5 / 189.0)))
            c2_x = px + int(round(pw * (165.5 / 189.0)))
            self._draw_bitmap_digits(screen, f"{s:02d}", px + pw - int(round(3 * sx)), y, sx, sy, font_fn)
            self._draw_bitmap_digits(screen, f"{m:02d}", c2_x - int(round(2 * sx)), y, sx, sy, font_fn)
            self._draw_bitmap_digits(screen, f"{h}", c1_x - int(round(3 * sx)), y, sx, sy, font_fn)
        else:
            c1_x = px + int(round(pw * (146.5 / 199.0)))
            c2_x = px + int(round(pw * (170.5 / 199.0)))
            self._draw_bitmap_digits(screen, f"{s:02d}", px + pw - int(round(6 * sx)), y, sx, sy, font_fn)
            self._draw_bitmap_digits(screen, f"{m:02d}", c2_x - int(round(3 * sx)), y, sx, sy, font_fn)
            self._draw_bitmap_digits(screen, f"{h}", c1_x - int(round(4 * sx)), y, sx, sy, font_fn)

    def _draw_pc_panel_box(self, screen: pygame.Surface, rect: pygame.Rect) -> None:
        surf = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        for row in range(rect.h):
            t = row / max(1, rect.h - 1)
            r = int(14 + 22 * (1.0 - t))
            g = int(78 + 56 * (1.0 - t))
            b = int(134 + 54 * (1.0 - t))
            pygame.draw.line(surf, (r, g, b, 232), (0, row), (rect.w - 1, row))
        pygame.draw.rect(surf, (150, 222, 255, 235), (0, 0, rect.w, rect.h), width=1, border_radius=5)
        screen.blit(surf, rect.topleft)

    def _draw_hud_panels(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        blk: FlowBlock,
        visited_e0: Set[int],
        play_seconds: float,
        font_fn,
        scene_no: Optional[int],
    ) -> None:
        sx = vp.w / 640.0
        sy = vp.h / 480.0
        f_big = font_fn(max(20, int(round(26 * sy))), bold=True)
        f_pc = font_fn(max(11, int(round(12 * sy))), bold=True)
        blk_pct = int(round(100.0 * sum(1 for f in blk.e0_flags if f in visited_e0) / max(1, len(blk.e0_flags))))
        route_pct = int(round(100.0 * len(visited_e0) / max(1, self.data.total_e0_flags)))

        pw = int(round(192 * sx))
        px = vp.right - pw - int(round(4 * sx))
        y_top = vp.bottom - int(round(184 * sy))

        def _blit_panel(surf: Optional[pygame.Surface], x: int, y: int, w: int, h: int) -> None:
            if surf is not None:
                screen.blit(pygame.transform.smoothscale(surf, (w, h)), (x, y))
            else:
                self._draw_pc_panel_box(screen, pygame.Rect(x, y, w, h))

        if self.submode == "macro":
            ph1 = int(round(52 * sy))
            _blit_panel(self.assets.route_panel, px, y_top, pw, ph1)
            self._draw_bitmap_digits(screen, f"{route_pct}", px + int(round(pw * (171.0 / 199.0))), y_top + int(round(10.0 * sy)), sx, sy, font_fn)
            self._draw_play_time_slots(screen, play_seconds, px, pw, y_top + int(round(34.5 * sy)), sx, sy, font_fn)

            y2 = y_top + ph1 + int(3 * sy)
            ph2 = int(round(64 * sy))
            _blit_panel(self.assets.block_panel, px, y2, pw, ph2)
            self._draw_bitmap_digits(screen, f"{blk_pct}", px + int(round(pw * (167.0 / 194.0))), y2 + int(round(7.5 * sy)), sx, sy, font_fn)
            l_t = f_big.render(blk.label, True, (245, 250, 255))
            screen.blit(l_t, (px + (pw - l_t.get_width()) // 2, y2 + int(29 * sy)))

            y3 = y2 + ph2 + int(3 * sy)
            ph3 = int(round(50 * sy))
            self._draw_pc_panel_box(screen, pygame.Rect(px, y3, pw, ph3))
            for li, line in enumerate(("Wheel / +/- : Zoom", "Click / Enter : 3D Map", "R-Click / Esc : Exit")):
                lt = f_pc.render(line, True, (240, 248, 255))
                screen.blit(lt, (px + int(10 * sx), y3 + int((6 + li * 14) * sy)))
        else:
            ph1 = int(round(52 * sy))
            _blit_panel(self.assets.scene_panel, px, y_top, pw, ph1)
            if scene_no is not None:
                self._draw_bitmap_digits(screen, f"{scene_no}", px + pw - int(12 * sx), y_top + int(round(8.5 * sy)), sx, sy, font_fn)
            self._draw_play_time_slots(screen, play_seconds, px, pw, y_top + int(round(33.0 * sy)), sx, sy, font_fn, is_scene_panel=True)

            y2 = y_top + ph1 + int(4 * sy)
            ph2 = int(round(64 * sy))
            _blit_panel(self.assets.block_panel, px, y2, pw, ph2)
            self._draw_bitmap_digits(screen, f"{blk_pct}", px + int(round(pw * (167.0 / 194.0))), y2 + int(round(7.5 * sy)), sx, sy, font_fn)
            l_t = f_big.render(blk.label, True, (245, 250, 255))
            screen.blit(l_t, (px + (pw - l_t.get_width()) // 2, y2 + int(29 * sy)))

            bar_h = int(round(38 * sy))
            bar_y = vp.bottom - bar_h
            self._draw_pc_panel_box(screen, pygame.Rect(vp.x, bar_y, vp.w, bar_h))
            for htxt, xfrac in (
                ("L-Drag: Move", 0.02),
                ("Wheel: Zoom", 0.21),
                ("R-Drag: Rotate", 0.38),
                ("Click: Jump", 0.57),
            ):
                hs = f_pc.render(htxt, True, (245, 250, 255))
                screen.blit(hs, (vp.x + int(vp.w * xfrac), bar_y + (bar_h - hs.get_height()) // 2))

            self.home_rect = pygame.Rect(vp.x + int(vp.w * 0.74), bar_y + 5, int(vp.w * 0.115), bar_h - 10)
            self.exit_rect = pygame.Rect(vp.x + int(vp.w * 0.87), bar_y + 5, int(vp.w * 0.115), bar_h - 10)
            for r_btn, lbl in ((self.home_rect, "Home (H)"), (self.exit_rect, "Back (Esc)")):
                pygame.draw.rect(screen, (25, 110, 180), r_btn, border_radius=4)
                pygame.draw.rect(screen, (180, 235, 255), r_btn, width=1, border_radius=4)
                bs = f_pc.render(lbl, True, (255, 255, 255))
                screen.blit(bs, (r_btn.centerx - bs.get_width() // 2, r_btn.centery - bs.get_height() // 2))

    def _draw_macro(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        visited_a0: Set[int],
        visited_e0: Set[int],
        play_seconds: float,
        font_fn,
    ) -> None:
        unlocked = {i for i in range(len(self.data.blocks)) if self.is_block_unlocked(i, visited_a0, visited_e0)}
        zscale = self.macro_zoom * (vp.h / 480.0)
        cx, cz = float(self.macro_cam[0]), float(self.macro_cam[1])

        def _to_scr(wx: float, wz: float) -> Tuple[int, int]:
            return (
                int(round(vp.centerx + (wx - cx) * zscale)),
                int(round(vp.centery - (wz - cz) * zscale)),
            )

        # 1. Exact PS2 Macro connector lines from AQDATA[20] sub[27] entry[0]
        line_w = max(2, int(round(zscale * 0.085)))
        for (x0, z0), (x1, z1) in self.data.macro_edges:
            p0 = _to_scr(x0, z0)
            p1 = _to_scr(x1, z1)
            if (max(p0[0], p1[0]) < vp.left or min(p0[0], p1[0]) > vp.right or
                    max(p0[1], p1[1]) < vp.top or min(p0[1], p1[1]) > vp.bottom):
                continue
            pygame.draw.line(screen, (145, 148, 156), p0, p1, line_w)

        # 2. Exact PS2 Macro plates (width=2.5, height=1.5 in PS2 world units)
        pw = max(14, int(round(2.5 * zscale)))
        ph = max(9, int(round(1.5 * zscale)))
        for bi, blk in enumerate(self.data.blocks):
            sx_p, sy_p = _to_scr(blk.pos_2d[0], blk.pos_2d[1])
            rect = pygame.Rect(sx_p - pw // 2, sy_p - ph // 2, pw, ph)
            if not vp.colliderect(rect):
                continue
            self.hit_rects.append((bi, rect))

            is_unlocked = bi in unlocked
            is_cur = bi == self.current_block
            is_sel = bi == self.selected_block
            if not is_unlocked:
                pygame.draw.rect(screen, (0, 0, 0), rect)
                pygame.draw.rect(screen, (220, 224, 232), rect, width=max(1, pw // 60))
                continue

            style = "red" if is_cur else "yellow"
            plate_s = self.assets.get_plate_surface(blk.uv_rect, style)
            if plate_s is not None:
                screen.blit(pygame.transform.smoothscale(plate_s, (rect.w, rect.h)), rect.topleft)
                if is_sel:
                    pygame.draw.rect(screen, (255, 255, 180) if not is_cur else (255, 95, 95), rect, width=2)
            else:
                col = (225, 16, 16) if is_cur else (255, 222, 14)
                pygame.draw.rect(screen, col, rect)
                f_lbl = font_fn(max(10, int(rect.h * 0.56)), bold=True)
                ts = f_lbl.render(blk.label, True, (255, 210, 210) if is_cur else (235, 185, 0))
                screen.blit(ts, (rect.centerx - ts.get_width() // 2, rect.centery - ts.get_height() // 2))

        self._draw_hud_panels(screen, vp, self.data.blocks[self.selected_block], visited_e0, play_seconds, font_fn, None)

    def _draw_detail(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        visited_e0: Set[int],
        current_ram_e0: Set[int],
        play_seconds: float,
        font_fn,
        tick_ms: int,
    ) -> None:
        blk = self.data.blocks[self.selected_block]
        nodes = blk.nodes
        if not nodes:
            return

        unlocked_nodes = {i for i in range(len(nodes)) if self.is_node_unlocked(self.selected_block, i, visited_e0)}
        current_path_nodes = {
            i for i, nd in enumerate(nodes)
            if (self.selected_block == self.current_block and (nd.scene_no in current_ram_e0 or i == self.current_node or nd.node_type == 13))
        }

        # 1. Exact PS2 3D pipes from AQDATA[20] sub[27] entry[2 + bi]
        if blk.pipes:
            p0s = np.array([p.p0 for p in blk.pipes], dtype=np.float32)
            p1s = np.array([p.p1 for p in blk.pipes], dtype=np.float32)
            s0, z0 = self._project_points(p0s, self.cam_target, self.yaw, self.pitch, self.dist, vp)
            s1, z1 = self._project_points(p1s, self.cam_target, self.yaw, self.pitch, self.dist, vp)
            pipe_layer = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            for i in range(len(blk.pipes)):
                if z0[i] < 0.6 or z1[i] < 0.6:
                    continue
                avg_z = 0.5 * (float(z0[i]) + float(z1[i]))
                w_px = max(2, min(7, int(round(52.0 / max(2.0, avg_z)))))
                pygame.draw.line(
                    pipe_layer,
                    (195, 200, 210, 165),
                    (int(s0[i, 0] - vp.x), int(s0[i, 1] - vp.y)),
                    (int(s1[i, 0] - vp.x), int(s1[i, 1] - vp.y)),
                    w_px,
                )
            screen.blit(pipe_layer, vp.topleft)

        # 2. Exact PS2 3D scene cubes
        centers = np.array([n.pos_3d for n in nodes], dtype=np.float32)
        _, c_depths = self._project_points(centers, self.cam_target, self.yaw, self.pitch, self.dist, vp)
        order = np.argsort(-c_depths)

        cube_half = 0.92
        for ni in order:
            idx = int(ni)
            zc = float(c_depths[idx])
            if zc < 0.8:
                continue
            nd = nodes[idx]
            is_start = nd.node_type == 13
            local_verts = _START_PRISM_VERTS if is_start else (_CUBE_VERTS * cube_half)
            verts = local_verts + np.array(nd.pos_3d, dtype=np.float32)
            v2, vz = self._project_points(verts, self.cam_target, self.yaw, self.pitch, self.dist, vp)
            if np.any(vz < 0.5):
                continue

            xs, ys = v2[:, 0], v2[:, 1]
            rect = pygame.Rect(int(xs.min()), int(ys.min()), max(4, int(xs.max() - xs.min())), max(4, int(ys.max() - ys.min())))
            if not vp.colliderect(rect):
                continue
            self.hit_rects.append((idx, rect))

            is_cur = self.selected_block == self.current_block and idx == self.current_node
            is_sel = idx == self.selected_node
            is_on_cur_path = idx in current_path_nodes
            is_vis = idx in unlocked_nodes

            if is_cur or is_sel:
                faces = _START_PRISM_FACES if is_start else _CUBE_FACES
                # Fixed directional face brightness (indexed by face id, never sort order)
                face_lit = (0.72, 0.88, 0.56, 1.00, 0.82, 0.62, 0.76)
                base_rgb = (235, 22, 22) if is_cur else (248, 208, 20)
                face_order = sorted(range(len(faces)), key=lambda fi: -float(np.mean(vz[list(faces[fi])])))
                cube_s = pygame.Surface((rect.w + 8, rect.h + 8), pygame.SRCALPHA)
                ox, oy = rect.x - 4, rect.y - 4
                for fi in face_order:
                    poly = [(int(v2[vi, 0] - ox), int(v2[vi, 1] - oy)) for vi in faces[fi]]
                    lit = face_lit[fi % len(face_lit)]
                    col = (int(base_rgb[0] * lit), int(base_rgb[1] * lit), int(base_rgb[2] * lit), 175)
                    pygame.draw.polygon(cube_s, col, poly)
                screen.blit(cube_s, (ox, oy))

                c_proj, _ = self._project_points(
                    np.array([nd.pos_3d], dtype=np.float32),
                    self.cam_target,
                    self.yaw,
                    self.pitch,
                    self.dist,
                    vp,
                )
                ocx, ocy = int(c_proj[0, 0]), int(c_proj[0, 1])
                orb_r = max(4, int(min(rect.w, rect.h) * 0.24))
                pygame.draw.circle(screen, (255, 215, 215) if is_cur else (255, 240, 120), (ocx, ocy), orb_r)
                pygame.draw.circle(screen, (255, 250, 250), (ocx - orb_r // 4, ocy - orb_r // 4), max(2, orb_r // 2))

                t_ang = tick_ms / 420.0
                for ring_tilt, rcol in ((0.45, (255, 195, 45)), (-0.55, (245, 245, 255))):
                    rpts = []
                    for k in range(18):
                        a = (k / 18.0) * math.tau + t_ang
                        rx = math.cos(a) * (cube_half * 0.62)
                        ry = math.sin(a) * (cube_half * 0.62) * math.sin(ring_tilt)
                        rz = math.sin(a) * (cube_half * 0.62) * math.cos(ring_tilt)
                        rpts.append([nd.pos_3d[0] + rx, nd.pos_3d[1] + ry, nd.pos_3d[2] + rz])
                    rp2, _ = self._project_points(
                        np.array(rpts, dtype=np.float32),
                        self.cam_target,
                        self.yaw,
                        self.pitch,
                        self.dist,
                        vp,
                    )
                    pygame.draw.lines(screen, rcol, True, [(int(x), int(y)) for x, y in rp2], 2)
            elif is_on_cur_path:
                # Current-playthrough visited cubes & start prism: solid directional-lit dark red
                faces = _START_PRISM_FACES if is_start else _CUBE_FACES
                face_lit = (0.70, 0.90, 0.48, 1.00, 0.80, 0.56, 0.74)
                face_order = sorted(range(len(faces)), key=lambda fi: -float(np.mean(vz[list(faces[fi])])))
                for fi in face_order:
                    poly = [(int(v2[vi, 0]), int(v2[vi, 1])) for vi in faces[fi]]
                    lit = face_lit[fi % len(face_lit)]
                    pygame.draw.polygon(screen, (int(170 * lit), int(14 * lit), int(14 * lit)), poly)
            elif is_vis:
                # Visited on a previous playthrough: translucent gray cube
                cube_s = pygame.Surface((rect.w + 4, rect.h + 4), pygame.SRCALPHA)
                ox, oy = rect.x - 2, rect.y - 2
                for f in (_START_PRISM_FACES if is_start else _CUBE_FACES):
                    poly = [(int(v2[vi, 0] - ox), int(v2[vi, 1] - oy)) for vi in f]
                    pygame.draw.polygon(cube_s, (145, 150, 160, 75), poly)
                screen.blit(cube_s, (ox, oy))
                if not is_start:
                    for e0, e1 in _CUBE_EDGES:
                        pygame.draw.line(
                            screen,
                            (220, 225, 235),
                            (int(v2[e0, 0]), int(v2[e0, 1])),
                            (int(v2[e1, 0]), int(v2[e1, 1])),
                            1,
                        )
            else:
                if is_start:
                    for f in _START_PRISM_FACES:
                        poly = [(int(v2[vi, 0]), int(v2[vi, 1])) for vi in f]
                        pygame.draw.polygon(screen, (185, 192, 205), poly, 1)
                else:
                    for e0, e1 in _CUBE_EDGES:
                        pygame.draw.line(
                            screen,
                            (185, 192, 205),
                            (int(v2[e0, 0]), int(v2[e0, 1])),
                            (int(v2[e1, 0]), int(v2[e1, 1])),
                            1,
                        )

        sel_nd = nodes[min(self.selected_node, len(nodes) - 1)]
        self._draw_hud_panels(screen, vp, blk, visited_e0, play_seconds, font_fn, sel_nd.scene_no)

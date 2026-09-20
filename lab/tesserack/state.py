"""Game state extraction from Pokemon FireRed (GBA) memory.

Addresses were verified empirically against a real save rather than taken from
documentation - published FireRed RAM maps proved wrong in two places (see
Addresses below). Every value here has been observed matching on-screen state.

IMPORTANT - DMA protection: FireRed relocates SaveBlock1/SaveBlock2 every
frame as an anti-tamper measure, so their pointers must be re-read for each
access and a group of related reads must not step frames in between. Caching a
base pointer across a frame boundary yields garbage.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from .emulator import Emulator


# Gen 3 English text encoding.
CHAR_TERMINATOR = 0xFF
_UPPER, _LOWER = 0xBB, 0xD5


def decode_text(data: bytes) -> str:
    """Decode Gen 3 encoded text (0xBB..0xD4 = A-Z, 0xD5..0xEE = a-z)."""
    out = []
    for b in data:
        if b == CHAR_TERMINATOR:
            break
        if _UPPER <= b <= 0xD4:
            out.append(chr(ord("A") + b - _UPPER))
        elif _LOWER <= b <= 0xEE:
            out.append(chr(ord("a") + b - _LOWER))
        elif b == 0x00:
            out.append(" ")
    return "".join(out).strip()


class Addresses:
    """Pokemon FireRed (USA) v1.0 - AGB-BPRE.

    Offsets prefixed SB1_/SB2_ are relative to the dereferenced SaveBlock
    pointer, not absolute.

    Cross-checked against pret/pokefirered include/global.h (struct SaveBlock1
    / SaveBlock2), which agrees with every value measured in-game and
    contradicts DataCrystal in two places - see the notes below.
    """

    # SaveBlock pointers (IWRAM). These relocate every frame.
    SAVEBLOCK1_PTR = 0x03005008
    SAVEBLOCK2_PTR = 0x0300500C

    # SaveBlock1-relative. decomp: struct Coords16 pos.
    SB1_PLAYER_X = 0x0000  # s16
    SB1_PLAYER_Y = 0x0002  # s16
    # decomp: /*0x0004*/ struct WarpData location, and
    #   struct WarpData { s8 mapGroup; s8 mapNum; ... }
    # so +0x04 is the GROUP (bank) and +0x05 the number. DataCrystal documents
    # these the other way round. Measured in-game: Pallet Town = (3, 0),
    # player's bedroom = (4, 1), both matching the decomp's map_groups.json.
    SB1_MAP_BANK = 0x0004
    SB1_MAP_NUM = 0x0005
    # decomp: /*0x0290*/ u32 money. DataCrystal lists +0x0218 "(possibly
    # +0x0290)"; +0x0290 is correct, found independently by scanning for a u32
    # XOR-ing to 3000 (starting cash).
    SB1_MONEY = 0x0290  # u32, XOR-encrypted with SB2_SECURITY_KEY
    SB1_FLAGS = 0x0EE0  # decomp: u8 flags[NUM_FLAG_BYTES]

    # Bag pockets. decomp: struct ItemSlot { u16 itemId; u16 quantity; }.
    # Quantities are XOR-encrypted with the low half of the security key.
    # Slot counts derive from the gaps between consecutive pocket offsets.
    SB1_BAG_POCKETS = (
        ("items", 0x0310, 42),
        ("key_items", 0x03B8, 30),
        ("poke_balls", 0x0430, 13),
        ("tm_hm", 0x0464, 58),
        ("berries", 0x054C, 43),
    )

    # SaveBlock2-relative. decomp: u8 playerName[8] at 0x000.
    SB2_PLAYER_NAME = 0x0000  # 8 bytes, 0xFF-terminated
    SB2_SECURITY_KEY = 0x0F20  # u32, XOR key for money and item quantities

    # Static EWRAM globals (outside the DMA-shifted SaveBlock region).
    PARTY_COUNT = 0x02024029
    PARTY_START = 0x02024284
    MON_SIZE = 100

    # gEnemyParty - the opposing side's roster during a battle, same 100-byte
    # struct and layout as PARTY_START (slot N is unused iff personality == 0,
    # same test _read_pokemon already uses; no separate count register is
    # needed). Community RAM map lists PARTY_START as "Party Pokemon 1" at this
    # same address, cross-checking this table, and this entry (0x0202402C,
    # "Enemy Pokemon 1") at the same 100-byte stride. VERIFIED live: triggered
    # a Route 2 wild encounter and decrypted species=10/level=5/hp=20/20 here,
    # matching a screenshot reading "CATERPIE Lv5" at full HP exactly, while
    # the existing PARTY_START read gave species=56 (Mankey) matching "Go!
    # MANKEY!" in the same frame.
    ENEMY_PARTY_START = 0x0202402C

    # FireRed battle globals. Verified against the seed 7/2024 Grimer saves:
    # active player slots 2/0, disabled Ember/Scratch, timer 4/start value 5.
    BATTLERS_COUNT = 0x02023BCC
    BATTLER_PARTY_INDEXES = 0x02023BCE
    BATTLER_POSITIONS = 0x02023BD6
    DISABLE_STRUCTS = 0x02023E0C
    DISABLE_STRUCT_SIZE = 0x1C  # pret include/battle.h: struct DisableStruct

    # Party Pokemon. Species/moves/exp live in the encrypted substructures at
    # +0x20..+0x4F; the tail fields below are plaintext, which is why level and
    # HP work without decryption.
    MON_PERSONALITY = 0x00  # u32
    MON_OT_ID = 0x04  # u32
    MON_NICKNAME = 0x08  # 10 bytes
    MON_SUBSTRUCTS = 0x20  # 4 x 12 bytes, XOR-encrypted, order set by PID % 24
    MON_STATUS = 0x50  # u32
    MON_LEVEL = 0x54
    MON_CURRENT_HP = 0x56  # u16
    MON_MAX_HP = 0x58  # u16

    # Badges are event flags, not a bitfield byte. FLAG_BADGE01_GET = 0x820
    # lands at SB1_FLAGS + 0x820//8 = +0x0FE4, bit 0.
    # Verified against a Boulder-Badge save: flag 0x820 set, 0x821..0x827 clear,
    # giving badge_count == 1. Badges 2-8 are inferred to be consecutive but
    # have not been observed - confirm when a second badge is available.
    BADGE_FLAG_BASE_BIT = 0x820

    # gBattleTypeFlags. DO NOT use this as an in-battle test: it is set when a
    # battle starts and never cleared, so it reads 0x04 in the overworld
    # afterwards. Measured across three states (pre-battle / in battle / post-
    # battle) it gives 0 / 4 / 4 - indistinguishable from still fighting.
    # Kept only for reference. (0x02022B4B, the other documented candidate,
    # stayed 0 even during a battle.)
    BATTLE_TYPE_FLAGS = 0x02022B4C

    # Bit meanings, from pret/pokefirered include/constants/battle.h. Only
    # meaningful while a battle is actually running (see BATTLE_ACTIVE_PROBES);
    # outside one these are stale values from the last battle.
    BATTLE_TYPE_DOUBLE = 1 << 0
    BATTLE_TYPE_IS_MASTER = 1 << 2  # set for all local battles; wild = 0x04
    BATTLE_TYPE_TRAINER = 1 << 3
    BATTLE_TYPE_SAFARI = 1 << 7

    # Battle scratch RAM that is zeroed when a battle ends. Each of these was
    # verified to read 0 in the overworld before any battle, non-zero during a
    # wild battle, and 0 again in the overworld afterwards. Several are sampled
    # because the individual values are battle-data dependent (species, HP,
    # etc.) and any one of them could legitimately be zero in some encounter.
    BATTLE_ACTIVE_PROBES = (0x020228B5, 0x02022978, 0x02022BB8, 0x02022BCC)

    # Currently-loaded map layout for WALKABILITY. decomp (global.fieldmap.h):
    #   struct BackupMapLayout { s32 Xsize; s32 Ysize; u16 *map; }  (VMap)
    # at a FIXED IWRAM address that, unlike the SaveBlock pointers, does NOT
    # relocate per frame (verified stable over 30 frames). Each grid entry is a
    # u16: metatile id in bits 0-9, COLLISION in bits 10-11, elevation 12-15.
    # A player at map (x, y) sits at buffer index (x+MAP_OFFSET)+(y+MAP_OFFSET)
    # *Xsize - the border is MAP_OFFSET=7 wide. Located by scanning RAM (the
    # published address was not trusted) and verified: the collision bit
    # predicted real move success 60/60 on a random walk in Pallet Town.
    VMAP = 0x03005040
    MAP_OFFSET = 7
    MAPGRID_COLLISION_MASK = 0x0C00
    MAPGRID_COLLISION_SHIFT = 10

    # Current map header (gMapHeader), for GOAL-BEARING. decomp: struct MapHeader
    # whose `connections` field (+0x0C) points into ROM to
    #   struct MapConnections { s32 count; struct MapConnection *connections; }
    # each struct MapConnection { u8 direction; u32 offset; u8 mapGroup; u8 mapNum }
    # naming a neighbouring map and the direction to it: 1=S 2=N 3=W 4=E. A FIXED
    # EWRAM global (verified stable over 30 frames) - read directly, no DMA chase.
    # Found by scanning; the connections matched real geography (Route 2 -> N
    # Pewter City, S Viridian City; Pallet -> N Route 1, S Route 21).
    GMAPHEADER = 0x02036DFC
    MAPHEADER_CONNECTIONS_OFF = 0x0C

    # gObjectEvents - the LIVE NPC/player sprite table (not the map's static
    # event list): 16 slots of 0x24 bytes, slot 0 always the player. Byte 0
    # bit 0 is the "active" flag; the current tile is a u16 pair at +0x10/+0x12
    # in BUFFER coordinates, so subtract MAP_OFFSET to get map coordinates
    # (the same frame as player_x/y and warp tiles).
    #
    # Address and layout verified in use by scripts/_movement_probe.py, which
    # reads this table every step to attribute blocked moves to a standing NPC
    # rather than to the collision grid. Promoted out of that probe because
    # talking to a specific NPC - the Pokemon Center nurse, and later a gym
    # leader - needs to know where they are, and guessing was not acceptable.
    OBJECT_EVENTS = 0x02036E38
    OBJECT_EVENT_STRIDE = 0x24
    OBJECT_EVENT_COUNT = 16
    OBJECT_EVENT_X_OFF = 0x10
    OBJECT_EVENT_Y_OFF = 0x12
    CONNECTION_DIR = {1: (0, 1), 2: (0, -1), 3: (-1, 0), 4: (1, 0)}  # dir -> (dx, dy)

    # Warps (building/gate/cave entrances), for goal-bearing through gates that
    # connections do not cover. decomp: MapHeader.events (+0x04) -> struct
    # MapEvents { u8 objectEventCount; u8 warpCount; u8 coordEventCount;
    #   u8 bgEventCount; <ptr>objectEvents; <ptr>warps; <ptr>coordEvents;
    #   <ptr>bgEvents } so warpCount is at +1 and the warp array pointer at +8.
    # Each struct WarpEvent { s16 x; s16 y; u8 elevation; u8 warpId; u8 mapNum;
    #   u8 mapGroup } is 8 bytes: the destination map and the tile you step on.
    MAPHEADER_EVENTS_OFF = 0x04
    MAPEVENTS_WARPCOUNT_OFF = 0x01
    MAPEVENTS_WARPS_PTR_OFF = 0x08
    WARP_STRUCT_SIZE = 8
    WARP_DEST_NUM_OFF = 0x06
    WARP_DEST_GROUP_OFF = 0x07


@dataclass
class Pokemon:
    species_id: int
    level: int
    current_hp: int
    max_hp: int
    nickname: str = ""
    # (move_id, current_pp) x up to 4, in the FIGHT menu's slot order. Empty
    # slots are (0, 0). Decrypted from the Attacks substructure the same way
    # species comes from Growth - see StateReader._read_moves.
    moves: tuple = ()
    status: int = 0

    @property
    def hp_fraction(self) -> float:
        """Current HP as a fraction, clamped to [0, 1].

        current_hp and max_hp are two independent u16 reads and are not
        written atomically (level-up, party insertion), so current_hp > max_hp
        is reachable on a torn read. This value is fed straight into
        encode_state, where every other feature is bounded - an unclamped
        ratio would reintroduce exactly the out-of-range input that splitting
        map_id was meant to remove.
        """
        if self.max_hp <= 0:
            return 0.0
        return min(self.current_hp / self.max_hp, 1.0)

    @property
    def species_name(self) -> str:
        """Species name from the id. Gen 3 numbers Kanto by National Dex, so
        the dex order gives the mapping directly. Imported lazily because
        tasks.py imports this module."""
        from .tasks import SPECIES_BY_ID
        return SPECIES_BY_ID.get(self.species_id, f"#{self.species_id}")


@dataclass
class GameState:
    # Location
    map_id: int  # bank << 8 | number, so a single comparable int
    player_x: int
    player_y: int
    map_bank: int = 0
    map_num: int = 0

    # Party
    party: list[Pokemon] = field(default_factory=list)

    # Progress
    badges: int = 0  # Bitfield: 8 badges

    # Resources
    money: int = 0
    items: dict[int, int] = field(default_factory=dict)
    story_flags: dict[str, bool] = field(default_factory=dict)

    # Battle
    in_battle: bool = False
    enemy_hp: Optional[int] = None
    # gBattleTypeFlags. Only meaningful while in_battle is True - the register
    # is not cleared on battle end, so outside a battle it is stale.
    battle_type: int = 0
    # The opposing party (1 mon for a wild battle, up to 6 for a trainer),
    # decrypted the same way as `party`. Only populated while in_battle - see
    # StateReader.read - so this is stale/empty outside a battle, like
    # battle_type. Which slot is CURRENTLY sent out is not tracked by a
    # separate RAM read (unverified address); callers determine it themselves,
    # e.g. "first slot with current_hp > 0" (see tesserack.battle).
    enemy_party: list[Pokemon] = field(default_factory=list)

    player_name: str = ""

    # Flattened local OBSTACLE patch centred on the player: 1.0 = blocked/wall
    # or off-map, 0.0 = walkable. Row-major over a (2r+1)x(2r+1) window. None
    # when not read (pre-boot / map layout unavailable). A SPARSE obstacle
    # encoding (walls light up, open space is 0) rather than a dense walkability
    # one: an all-1.0 walkability patch in open areas injected a large near-
    # constant offset that swamped the position features and froze the policy
    # (measured: grid contribution 0.525 vs 0.298 for the real features, eval
    # movement collapsed ~1000 -> ~50). Zero-in-the-open keeps the grid a signal
    # that only fires near walls. See encode_state.
    local_obstacles: Optional[tuple] = None

    # Flattened local VISITED patch centred on the player: 1.0 = this tile has
    # already been stepped on this run, 0.0 = not yet (or off-map). Row-major
    # over the same (2r+1)x(2r+1) window as local_obstacles. Unlike the other
    # patches this is agent HISTORY, not game memory, so the harness fills it
    # from its running visited-set (not the StateReader). None when unused.
    local_visited: Optional[tuple] = None

    # (dx, dy, available) bearing toward the next objective's map, a unit step in
    # the connection direction that starts the shortest known route there. Set
    # by the harness from its accumulated map-connectivity graph (agent history,
    # not a raw memory read). None when goal-bearing is off or no path is known.
    bearing: Optional[tuple] = None

    @property
    def is_trainer_battle(self) -> bool:
        """True for trainer battles, which cannot be fled."""
        return self.in_battle and bool(self.battle_type & Addresses.BATTLE_TYPE_TRAINER)

    @property
    def ball_count(self) -> int:
        """Total Poke Balls of any kind in the bag.

        Gen 3 item ids 1..12 are the ball types (Master, Ultra, Great, Poke,
        Safari, Net, Dive, Nest, Repeat, Timer, Luxury, Premier). Catching is
        pointless without one, so this gates the catch action path.
        """
        return sum(qty for item_id, qty in self.items.items() if 1 <= item_id <= 12)

    # A Gen 3 party holds six. A seventh catch is refused outright.
    MAX_PARTY_SIZE = 6

    @property
    def is_catchable_battle(self) -> bool:
        """A wild battle the player could actually throw a ball in.

        Trainer battles cannot be caught from, and the Safari Zone uses a
        different menu entirely.

        The party-space check is load-bearing, not defensive. With a full
        party the game refuses the throw ("You have no room for another
        POKeMON!") WITHOUT consuming a ball, so attempt_catch's
        did-the-ball-count-drop signal reads as "the menu was not ready" and
        it retries the whole sequence. Every subsequent wild encounter then
        burned five catch attempts plus a full escape_battle, per step -
        measured as a hard hang: two of three runs stopped advancing entirely
        after their first successful catch filled the party.
        """
        if not self.in_battle or self.is_trainer_battle:
            return False
        if self.battle_type & Addresses.BATTLE_TYPE_SAFARI:
            return False
        if len(self.party) >= self.MAX_PARTY_SIZE:
            return False
        return self.ball_count > 0

    @property
    def can_flee(self) -> bool:
        """Whether RUN is a legitimate option in the current battle.

        Trainer battles cannot be fled at all, and the Safari Zone uses a
        different menu entirely, so attempting the usual RUN sequence there
        just burns turns.
        """
        if not self.in_battle:
            return False
        blocked = Addresses.BATTLE_TYPE_TRAINER | Addresses.BATTLE_TYPE_SAFARI
        return not (self.battle_type & blocked)

    @property
    def badge_count(self) -> int:
        return bin(self.badges).count("1")

    @property
    def has_boulder_badge(self) -> bool:
        return bool(self.badges & 0x01)

    @property
    def has_cascade_badge(self) -> bool:
        return bool(self.badges & 0x02)

    def party_summary(self) -> str:
        if not self.party:
            return "No Pokemon"
        return ", ".join(
            # Show the species when the nickname differs, so a renamed
            # Pokemon is still identifiable to the planner.
            f"{p.nickname or p.species_name}"
            + (f" ({p.species_name})" if p.nickname and p.nickname != p.species_name else "")
            + f" Lv{p.level} ({p.current_hp}/{p.max_hp})"
            for p in self.party
        )

    @property
    def map_name(self) -> str:
        """Location name only, with no coordinates.

        Bundle resolution and location_changed_to tests key on this. Do not use
        `location` for that - it embeds coordinates, so it differs on every
        step and would make any location comparison fire constantly.
        """
        name = MAP_NAMES.get((self.map_bank, self.map_num))
        return name or f"MAP {self.map_bank}.{self.map_num}"

    @property
    def location(self) -> str:
        """Human-readable location string, for display."""
        return f"{self.map_name} ({self.player_x}, {self.player_y})"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "map_id": self.map_id,
            "map_bank": self.map_bank,
            "map_num": self.map_num,
            "player_x": self.player_x,
            "player_y": self.player_y,
            "location": self.location,
            "map_name": self.map_name,
            "party": [
                {
                    "species_id": p.species_id,
                    "species": p.species_name,
                    "level": p.level,
                    "current_hp": p.current_hp,
                    "max_hp": p.max_hp,
                    "nickname": p.nickname,
                }
                for p in self.party
            ],
            "badges": self.badges,
            "badge_count": self.badge_count,
            "story_flags": self.story_flags,
            "money": self.money,
            "in_battle": self.in_battle,
            "is_trainer_battle": self.is_trainer_battle,
            "enemy_hp": self.enemy_hp,
            "player_name": self.player_name,
        }


def _load_map_names() -> dict[tuple[int, int], str]:
    """(bank, number) -> location name, generated from pret/pokefirered.

    Source: data/maps/map_groups.json in the decomp, converted to spaced
    uppercase so the major Kanto names line up with the keys used in
    data/test-bundles.json. Spot-checked in-game: (3,0) PALLET TOWN,
    (4,0)/(4,1) the player's house floors.
    """
    path = Path(__file__).resolve().parent.parent / "data" / "firered_maps.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))["maps"]
    except (OSError, KeyError, ValueError):
        return {}
    out = {}
    for key, name in raw.items():
        bank, num = key.split(",")
        out[(int(bank), int(num))] = name
    return out


MAP_NAMES: dict[tuple[int, int], str] = _load_map_names()


# Substructure orderings, indexed by personality value % 24.
# G=Growth (holds species), A=Attacks, E=EVs/Condition, M=Miscellaneous.
_SUBSTRUCT_ORDERS = (
    "GAEM", "GAME", "GEAM", "GEMA", "GMAE", "GMEA",
    "AGEM", "AGME", "AEGM", "AEMG", "AMGE", "AMEG",
    "EGAM", "EGMA", "EAGM", "EAMG", "EMGA", "EMAG",
    "MGAE", "MGEA", "MAGE", "MAEG", "MEGA", "MEAG",
)


class StateReader:
    """Reads game state from emulator memory."""

    # Grace window for the in-battle probes, in emulator frames. Measured in
    # frames rather than in read() calls: callers sample at wildly different
    # rates (the RL loop every step, a boot loop not at all), and a read-count
    # grace lets a stale battle leak into a much later overworld read.
    BATTLE_GRACE_FRAMES = 30

    # Highest valid Gen 3 internal species index (411 = Deoxys, 412 = egg).
    # Anything above this out of the encrypted Growth substructure is a torn
    # read, not a Pokemon. See _read_species.
    MAX_SPECIES_ID = 412

    # Half-width of the local walkability window fed to the policy: radius 2 is
    # a 5x5 patch (25 features), which fits the 32 unused tail slots of the
    # state vector with room to spare.
    COLLISION_RADIUS = 2

    def __init__(self, emulator: Emulator):
        self.emu = emulator
        self._last_battle_frame: Optional[int] = None
        # party slot base address -> (personality, last valid species id).
        # Keyed on personality so a genuine change of occupant is not masked
        # by the previous tenant's cached species.
        self._last_species: dict[int, tuple[int, int]] = {}
        self._confirmed_badges = None
        self._pending_badges = None
        self._pending_badges_frame = 0

    def read(self) -> GameState:
        """Read full game state from memory.

        All SaveBlock-derived reads happen here without stepping frames, so the
        pointers stay valid for the duration of the read.
        """
        sb1 = self.emu.read_pointer(Addresses.SAVEBLOCK1_PTR)
        sb2 = self.emu.read_pointer(Addresses.SAVEBLOCK2_PTR)

        if not sb1 or not sb2:
            # Save structures not yet allocated (pre-boot).
            return GameState(map_id=0, player_x=0, player_y=0)

        bank = self.emu.read_memory(sb1 + Addresses.SB1_MAP_BANK)
        num = self.emu.read_memory(sb1 + Addresses.SB1_MAP_NUM)
        in_battle = self._read_in_battle()

        return GameState(
            map_id=(bank << 8) | num,
            map_bank=bank,
            map_num=num,
            player_x=self.emu.read_u16(sb1 + Addresses.SB1_PLAYER_X),
            player_y=self.emu.read_u16(sb1 + Addresses.SB1_PLAYER_Y),
            party=self._read_party(),
            badges=self._read_badges(sb1),
            money=self._read_money(sb1, sb2),
            items=self._read_items(sb1, sb2),
            story_flags={name: bool(self.emu.read_memory(sb1 + Addresses.SB1_FLAGS + flag // 8)
                                   & (1 << (flag % 8)))
                               and (name != 'surge_first_switch' or (bank, num) == (9, 6))
                               and (name != 'vermilion_tree_cut' or (bank, num) == (3, 5))
                         for name, flag in {'helped_bill': 0x233, 'ss_ticket': 0x234,
                                            'hm_cut': 0x237, 'recovered_dig': 0x23F,
                                            'mt_moon_fossil': 0x232,
                                            'surge_switches': 0x264,
                                            'surge_first_switch': 0x001,
                                            'vermilion_tree_cut': 0x012}.items()},
            in_battle=in_battle,
            battle_type=self.emu.read_u32(Addresses.BATTLE_TYPE_FLAGS),
            # Only decoded in-battle: outside one this address holds whatever
            # the last battle left there, and decoding 6 more encrypted slots
            # every idle step is wasted work training/navigation never uses.
            enemy_party=self._read_enemy_party() if in_battle else [],
            enemy_hp=None,
            player_name=decode_text(
                self.emu.read_memory_range(sb2 + Addresses.SB2_PLAYER_NAME, 8)
            ),
            local_obstacles=self._read_local_obstacles(
                self.emu.read_u16(sb1 + Addresses.SB1_PLAYER_X),
                self.emu.read_u16(sb1 + Addresses.SB1_PLAYER_Y),
            ),
        )

    def _read_local_obstacles(self, px: int, py: int) -> Optional[tuple]:
        """A (2r+1)x(2r+1) OBSTACLE patch around the player from VMap.

        1.0 where a tile's collision bits are set (a wall) or it is outside the
        loaded map buffer, 0.0 where it is walkable. This sparse "walls light
        up, open is zero" encoding matters: a dense all-1.0 walkability patch in
        open areas dominated the hidden layer and froze the policy. VMap sits at
        a fixed IWRAM address and does not relocate, so no pointer-chase guard is
        needed. Cheap - (2r+1)^2 u16 reads, ~25 at r=2.
        """
        xsize = self.emu.read_u32(Addresses.VMAP)
        ysize = self.emu.read_u32(Addresses.VMAP + 4)
        mapptr = self.emu.read_u32(Addresses.VMAP + 8)
        # Sanity-gate the layout: pre-boot or between maps these can be garbage.
        if not (1 <= xsize <= 1000 and 1 <= ysize <= 1000):
            return None
        if not (0x02000000 <= mapptr < 0x02040000):
            return None

        r = self.COLLISION_RADIUS
        off = Addresses.MAP_OFFSET
        out = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                gx, gy = px + dx + off, py + dy + off
                if 0 <= gx < xsize and 0 <= gy < ysize:
                    entry = self.emu.read_u16(mapptr + (gx + gy * xsize) * 2)
                    blocked = (entry & Addresses.MAPGRID_COLLISION_MASK) != 0
                    out.append(1.0 if blocked else 0.0)
                else:
                    out.append(1.0)  # off-map counts as a wall
        return tuple(out)

    # Metatile BEHAVIORS that block movement despite clear collision bits. The
    # collision mask misses thin decorations: fences/posts read behavior 0x60
    # (verified on the Viridian Forest gate, where BFS otherwise routed straight
    # into a fence). Signs and NPCs are separate events, handled elsewhere.
    IMPASSABLE_BEHAVIORS = frozenset({0x60})
    NUM_METATILES_IN_PRIMARY = 640

    def read_disabled_move(self, party_slot: int) -> int:
        """Current player's Disable restriction, never a stale field value.

        Battler positions identify the side; party indexes identify the mon.
        Disable is temporary battle state, not part of the saved party moves.
        """
        if not self.emu.read_memory(0x030030F0 + 0x439) & 2:
            return 0  # gMain.inBattle: field mode can retain battle scratch RAM
        count = self.emu.read_memory(Addresses.BATTLERS_COUNT)
        if count not in (2, 4):
            return 0
        for battler in range(count):
            position = self.emu.read_memory(Addresses.BATTLER_POSITIONS + battler)
            slot = self.emu.read_u16(Addresses.BATTLER_PARTY_INDEXES + 2 * battler)
            if position not in (0, 2) or slot != party_slot:
                continue
            base = Addresses.DISABLE_STRUCTS + battler * Addresses.DISABLE_STRUCT_SIZE
            if self.emu.read_memory(base + 0x0B) & 0xF:
                return self.emu.read_u16(base + 4)
        return 0

    def read_walkable_grid(self):
        """The WHOLE current map's walkability from VMap, for a planner that
        paths over it (not just the local patch the policy encodes).

        Returns (walkable, xsize, ysize) where `walkable` is a set of (x, y) in
        the player's own map coordinates (same frame as player_x/y and warp
        tiles) that are passable: collision bits clear AND the metatile behavior
        is not one of the impassable decorations the collision mask omits. The
        map buffer carries a border (MAP_OFFSET), so map coord x maps to buffer
        column x + off. Static per map, so callers cache it by (bank, num). None
        if the VMap layout looks unloaded (same gate as the local patch).
        """
        xsize = self.emu.read_u32(Addresses.VMAP)
        ysize = self.emu.read_u32(Addresses.VMAP + 4)
        mapptr = self.emu.read_u32(Addresses.VMAP + 8)
        if not (1 <= xsize <= 1000 and 1 <= ysize <= 1000):
            return None
        if not (0x02000000 <= mapptr < 0x02040000):
            return None
        # Tileset metatile-attribute tables, for each metatile's behavior.
        # MapLayout.primaryTileset (+0x10) / secondaryTileset (+0x14); each
        # Tileset's metatileAttributes is at +0x14 (FireRed puts the callback at
        # +0x10); attributes are u32, behavior = attr & 0x1FF.
        layout = self.emu.read_u32(Addresses.GMAPHEADER)
        pattr = self.emu.read_u32(self.emu.read_u32(layout + 0x10) + 0x14)
        sattr = self.emu.read_u32(self.emu.read_u32(layout + 0x14) + 0x14)
        n1 = self.NUM_METATILES_IN_PRIMARY

        def behavior(mid):
            if mid < n1:
                return self.emu.read_u32(pattr + mid * 4) & 0x1FF
            return self.emu.read_u32(sattr + (mid - n1) * 4) & 0x1FF

        off = Addresses.MAP_OFFSET
        walkable = set()
        self.terrain_blocks = set()
        self.encounter_tiles = set()
        jumps = {0x38: 'right', 0x39: 'left', 0x3A: 'up', 0x3B: 'down'}
        directions = {'up': (0,-1), 'down': (0,1), 'left': (-1,0), 'right': (1,0)}
        beh_cache = {}
        for gy in range(ysize):
            row = mapptr + gy * xsize * 2
            for gx in range(xsize):
                entry = self.emu.read_u16(row + gx * 2)
                mid = entry & 0x03FF
                beh = beh_cache.get(mid)
                if beh is None:
                    beh = beh_cache[mid] = behavior(mid)
                if beh in (0x02, 0x08, 0x0B) and not entry & Addresses.MAPGRID_COLLISION_MASK:
                    self.encounter_tiles.add((gx - off, gy - off))
                if beh in jumps:
                    x, y = gx - off, gy - off
                    walkable.add((x, y))
                    for action, (dx, dy) in directions.items():
                        if action != jumps[beh]:
                            self.terrain_blocks.add((x-dx, y-dy, action))
                            self.terrain_blocks.add((x, y, action))
                elif not entry & Addresses.MAPGRID_COLLISION_MASK and beh not in self.IMPASSABLE_BEHAVIORS:
                    walkable.add((gx - off, gy - off))
        return walkable, xsize, ysize

    def read_connections(self) -> list:
        """Current map's overworld connections: [(direction, bank, num), ...].

        direction is the Gen-3 constant (1=S 2=N 3=W 4=E). These are the
        route/city map-to-map links only, NOT building/gate warps. Read on
        demand by the harness for goal-bearing; empty for maps with no
        connections (interiors) or if the pointers look wrong.
        """
        cptr = self.emu.read_u32(Addresses.GMAPHEADER + Addresses.MAPHEADER_CONNECTIONS_OFF)
        if not (0x08000000 <= cptr < 0x0A000000):
            return []
        count = self.emu.read_u32(cptr)
        arr = self.emu.read_u32(cptr + 4)
        if not (1 <= count <= 12 and 0x08000000 <= arr < 0x0A000000):
            return []
        out = []
        for i in range(count):
            base = arr + i * 12
            d = self.emu.read_memory(base)
            if d in Addresses.CONNECTION_DIR:
                out.append((d, self.emu.read_memory(base + 8), self.emu.read_memory(base + 9)))
        return out

    def read_object_template(self, local_id):
        """RAM-declared object coordinates, including offscreen NPCs."""
        events = self.emu.read_u32(Addresses.GMAPHEADER + 4)
        if not 0x08000000 <= events < 0x0A000000:
            return None
        count = self.emu.read_memory(events)
        ptr = self.emu.read_u32(events + 4)
        if not (count <= 64 and 0x08000000 <= ptr < 0x0A000000):
            return None
        for i in range(count):
            base = ptr + 24 * i
            if self.emu.read_memory(base) == local_id:
                return (self.emu.read_u16(base + 4), self.emu.read_u16(base + 6))
        return None

    def read_player_facing(self):
        """Facing from the active player ObjectEvent (not a fixed slot)."""
        for i in range(Addresses.OBJECT_EVENT_COUNT):
            base = Addresses.OBJECT_EVENTS + i * Addresses.OBJECT_EVENT_STRIDE
            if self.emu.read_memory(base) & 1 and self.emu.read_memory(base + 2) & 1:
                return {1: 'down', 2: 'up', 3: 'left', 4: 'right'}.get(
                    self.emu.read_memory(base + 0x18) & 15)
        return None

    def read_object_events(self, include_player: bool = False) -> list:
        """Live NPC positions on the current map: [(slot, x, y), ...] in the
        player's own map coordinates.

        Slot 0 is the player and is skipped unless `include_player`. Inactive
        slots are omitted. Empty list rather than an exception if the table
        looks unpopulated - a caller that cannot find who it wants should
        decline to act, not crash.

        Exists so an interaction can be aimed at a SPECIFIC person. Pressing A
        blindly near NPCs is a documented way to break this project (it
        re-opens a defeated trainer's dialogue forever - see
        _navigate_step's stale-flag watchdog), so "walk to the nurse and talk"
        has to mean an actual verified tile, not a remembered map layout.
        """
        out = []
        for i in range(Addresses.OBJECT_EVENT_COUNT):
            base = Addresses.OBJECT_EVENTS + i * Addresses.OBJECT_EVENT_STRIDE
            if not (self.emu.read_memory(base) & 1):
                continue
            if i == 0 and not include_player:
                continue
            x = self.emu.read_u16(base + Addresses.OBJECT_EVENT_X_OFF)
            y = self.emu.read_u16(base + Addresses.OBJECT_EVENT_Y_OFF)
            out.append((i, x - Addresses.MAP_OFFSET, y - Addresses.MAP_OFFSET))
        return out

    def read_warps(self) -> list:
        """Current map's warps: [(dest_bank, dest_num, x, y), ...] - the building,
        gate and cave entrances on this map and where each leads. `x, y` are the
        warp tile in this map's coordinates (so the harness can point the bearing
        at it). Empty if the map has no warps or the pointers look wrong.

        Warps are what connections miss: Route 2 reaches Viridian Forest and
        Pewter reaches Mt Moon only THROUGH gate/cave warps, so goal-bearing
        cannot route past them on connections alone.
        """
        events = self.emu.read_u32(Addresses.GMAPHEADER + Addresses.MAPHEADER_EVENTS_OFF)
        if not (0x02000000 <= events < 0x04000000 or 0x08000000 <= events < 0x0A000000):
            return []
        count = self.emu.read_memory(events + Addresses.MAPEVENTS_WARPCOUNT_OFF)
        wptr = self.emu.read_u32(events + Addresses.MAPEVENTS_WARPS_PTR_OFF)
        if not (1 <= count <= 64 and 0x08000000 <= wptr < 0x0A000000):
            return []
        out = []
        for i in range(count):
            base = wptr + i * Addresses.WARP_STRUCT_SIZE
            x = self.emu.read_u16(base)
            y = self.emu.read_u16(base + 2)
            num = self.emu.read_memory(base + Addresses.WARP_DEST_NUM_OFF)
            grp = self.emu.read_memory(base + Addresses.WARP_DEST_GROUP_OFF)
            out.append((grp, num, x, y))
        return out

    def _read_money(self, sb1: int, sb2: int) -> int:
        """Money is stored XOR-encrypted against a per-save security key."""
        raw = self.emu.read_u32(sb1 + Addresses.SB1_MONEY)
        key = self.emu.read_u32(sb2 + Addresses.SB2_SECURITY_KEY)
        return raw ^ key

    def _read_badges(self, sb1: int) -> int:
        """Badges as a bitfield, assembled from consecutive event flags.

        Verified against the Boulder fixture and the recorded Cascade victory.
        """
        base_bit = Addresses.BADGE_FLAG_BASE_BIT
        badges = 0
        for i in range(8):
            bit = base_bit + i
            byte = self.emu.read_memory(sb1 + Addresses.SB1_FLAGS + bit // 8)
            if byte & (1 << (bit % 8)):
                badges |= 1 << i
        # Save-block relocation can expose a partly copied flag array on an
        # encounter's first frame. Live: a Route 4 wild encounter momentarily
        # read two badges despite never entering the gym. Changes must survive
        # a later read at least 60 emulator frames away; repeated reads of the
        # same frozen frame are not independent confirmation.
        now = self.emu.core.frame_counter
        if self._confirmed_badges is None:
            self._confirmed_badges = badges
        if badges == self._confirmed_badges:
            self._pending_badges = None
        elif badges != self._pending_badges:
            self._pending_badges = badges
            self._pending_badges_frame = now
        elif now - self._pending_badges_frame >= 60:
            self._confirmed_badges = badges
            self._pending_badges = None
        return self._confirmed_badges

    def _read_in_battle(self) -> bool:
        """Read gMain.inBattle, the engine-owned lifetime bit.

        gMain at 0x030030F0 was independently located from held/new key
        transitions. include/main.h puts inBattle at +0x439 bit 1. Verified
        against trainer, overworld, Center and cave screenshots. Scratch
        battle data can stay nonzero after a fight and cannot define lifetime.
        """
        return bool(self.emu.read_memory(0x03003529) & 2)

    def _read_party(self) -> list[Pokemon]:
        count = self.emu.read_memory(Addresses.PARTY_COUNT)
        party = []
        for i in range(min(count, 6)):
            pokemon = self._read_pokemon(Addresses.PARTY_START, i)
            if pokemon:
                party.append(pokemon)
        return party

    def _read_enemy_party(self) -> list[Pokemon]:
        """The opposing side's roster during a battle - see
        Addresses.ENEMY_PARTY_START. No count register is used (none is
        verified); an empty slot is personality == 0, same test the player
        side already relies on via _read_pokemon returning None."""
        party = []
        for i in range(6):
            pokemon = self._read_pokemon(Addresses.ENEMY_PARTY_START, i)
            if pokemon:
                party.append(pokemon)
        return party

    def _read_species(self, base: int, personality: int, ot_id: int) -> int:
        """Decrypt the Growth substructure to recover the species id.

        Gen 3 stores four 12-byte substructures at +0x20, each 32-bit word
        XOR-encrypted with (personality ^ otId). Which substructure sits in
        which slot is a permutation chosen by personality % 24. Species is the
        first u16 of the Growth substructure.

        Reads taken on the frame a battle starts can catch the substructures
        mid-rewrite and decrypt to nonsense - Charmander (4) was observed
        decoding as 26309 on exactly the step in_battle flipped False->True.
        Level and HP are plaintext and stayed correct through the same reads,
        so only the encrypted block is affected. An out-of-range value is
        therefore treated as a torn read and the slot's last good species is
        reused. This matters beyond the obvious: encode_state feeds
        species_id / 255.0 to the policy, so one bad read injects ~103 into a
        vector whose other entries are <= 1.6, and it made pokemon_evolved
        (the only repeatable Tier 3 test) fire on phantom evolutions.
        """
        key = personality ^ ot_id
        order = _SUBSTRUCT_ORDERS[personality % 24]
        growth_index = order.index("G")

        addr = base + Addresses.MON_SUBSTRUCTS + growth_index * 12
        word = self.emu.read_u32(addr) ^ key
        species = word & 0xFFFF

        # Gen 3 internal indices run 1..411, plus 412 for an egg.
        if 1 <= species <= self.MAX_SPECIES_ID:
            self._last_species[base] = (personality, species)
            return species

        cached = self._last_species.get(base)
        if cached and cached[0] == personality:
            return cached[1]
        return 0

    def _read_moves(self, base: int, personality: int, ot_id: int) -> tuple:
        """Decrypt the Attacks substructure: 4x (move_id u16, pp u8), the same
        way _read_species decrypts Growth - same key, same permutation table,
        just the "A" substructure instead of "G". VERIFIED live against a
        battle screenshot: a full-PP Scratch decoded here as (10, 35) matched
        the move-select screen reading "SCRATCH ... PP 35/35 TYPE/NORMAL"
        exactly, alongside Leer/Low Kick/Karate Chop at plausible partly-used
        PP for a Pokemon mid-playthrough, and a level-5 Caterpie's Tackle/
        String Shot with two trailing empty (0, 0) slots.
        """
        key = personality ^ ot_id
        order = _SUBSTRUCT_ORDERS[personality % 24]
        ai = order.index("A")
        addr = base + Addresses.MON_SUBSTRUCTS + ai * 12
        w0 = self.emu.read_u32(addr) ^ key
        w1 = self.emu.read_u32(addr + 4) ^ key
        w2 = self.emu.read_u32(addr + 8) ^ key
        move_ids = (w0 & 0xFFFF, (w0 >> 16) & 0xFFFF, w1 & 0xFFFF, (w1 >> 16) & 0xFFFF)
        pps = (w2 & 0xFF, (w2 >> 8) & 0xFF, (w2 >> 16) & 0xFF, (w2 >> 24) & 0xFF)
        return tuple(zip(move_ids, pps))

    def _read_pokemon(self, party_base: int, slot: int) -> Optional[Pokemon]:
        """Read Pokemon data from a party slot (0-5), for either side -
        `party_base` is Addresses.PARTY_START or ENEMY_PARTY_START."""
        base = party_base + (slot * Addresses.MON_SIZE)

        personality = self.emu.read_u32(base + Addresses.MON_PERSONALITY)
        if personality == 0:
            return None
        ot_id = self.emu.read_u32(base + Addresses.MON_OT_ID)

        return Pokemon(
            species_id=self._read_species(base, personality, ot_id),
            level=self.emu.read_memory(base + Addresses.MON_LEVEL),
            current_hp=self.emu.read_u16(base + Addresses.MON_CURRENT_HP),
            max_hp=self.emu.read_u16(base + Addresses.MON_MAX_HP),
            nickname=decode_text(
                self.emu.read_memory_range(base + Addresses.MON_NICKNAME, 10)
            ),
            moves=self._read_moves(base, personality, ot_id),
            status=self.emu.read_u32(base + Addresses.MON_STATUS),
        )

    def _read_items(self, sb1: int, sb2: int) -> dict[int, int]:
        """Read the bag. Item quantities are XOR-encrypted like money."""
        key = self.emu.read_u32(sb2 + Addresses.SB2_SECURITY_KEY) & 0xFFFF
        items: dict[int, int] = {}
        for _pocket, offset, count in Addresses.SB1_BAG_POCKETS:
            for i in range(count):
                addr = sb1 + offset + i * 4
                item_id = self.emu.read_u16(addr)
                if item_id == 0:  # empty slot terminates the pocket
                    break
                items[item_id] = self.emu.read_u16(addr + 2) ^ key
        return items

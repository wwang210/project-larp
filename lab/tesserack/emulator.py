"""mGBA emulator wrapper for Pokemon FireRed (GBA).

Replaces the previous PyBoy wrapper. The public API is kept identical so
harness.py and state.py are unaffected, with GBA-specific additions:
the L/R shoulder buttons and 16/32-bit reads for pointer chasing.

Requires the native mGBA library (libmgba.so.0.10) alongside the `mgba`
Python bindings - see lab/Dockerfile. The wheel does not bundle it.
"""

from pathlib import Path
from typing import Optional
import numpy as np

try:
    import mgba.core
    import mgba.image
    import mgba.log
    from mgba import ffi
    from mgba.gba import GBA
except ImportError as e:
    raise ImportError(
        "mgba not installed, or libmgba.so.0.10 is missing. "
        "Run the lab in Docker: docker build -t tesserack-lab:gba lab/"
    ) from e

# mGBA logs cartridge/BIOS chatter to stderr on every boot.
mgba.log.silence()


# Button name -> GBA key index. add_keys/clear_keys take indices, not masks.
KEYS = {
    "a": GBA.KEY_A,
    "b": GBA.KEY_B,
    "start": GBA.KEY_START,
    "select": GBA.KEY_SELECT,
    "up": GBA.KEY_UP,
    "down": GBA.KEY_DOWN,
    "left": GBA.KEY_LEFT,
    "right": GBA.KEY_RIGHT,
    "l": GBA.KEY_L,
    "r": GBA.KEY_R,
}


class Emulator:
    """Wrapper around mGBA for Pokemon FireRed."""

    def __init__(
        self,
        rom_path: str | Path,
        headless: bool = True,
        speed: int = 0,
        load_save: bool = True,
    ):
        self.rom_path = Path(rom_path)
        if not self.rom_path.exists():
            raise FileNotFoundError(f"ROM not found: {self.rom_path}")

        # headless/speed are accepted for config compatibility with the old
        # PyBoy wrapper. The mGBA bindings are always headless and uncapped.
        self.headless = headless
        self.speed = speed

        self.core = mgba.core.load_path(str(self.rom_path))
        if self.core is None:
            raise RuntimeError(f"mGBA failed to load ROM: {self.rom_path}")

        # Video buffer must be attached before reset or frames render nowhere.
        # Held on self so it is not garbage collected out from under the core.
        self._image = mgba.image.Image(*self.core.desired_video_dimensions())
        self.core.set_video_buffer(self._image)

        # Attach the cartridge battery save sitting next to the ROM, the same
        # way real hardware or a desktop emulator would. Without this the game
        # boots to a brand new file and any progress in the .sav is invisible.
        # Must happen before reset so the save is present when the game reads it.
        if load_save:
            self.core.autoload_save()

        self.core.reset()

        # Optional hook fired DURING stepping, every frame_hook_interval
        # emulator frames. Watch/server mode uses it to stream the frames that
        # occur while an action is executing - the actual walking animation -
        # rather than only the single frame after the action completes, which
        # is what made the browser view teleport a tile at a time. None in
        # every training run, so it costs nothing there.
        self.frame_hook = None
        self.frame_hook_interval = 2
        self._frame_hook_counter = 0

    # ---------- identity ----------

    @property
    def game_code(self) -> str:
        """Cartridge game code, e.g. 'AGB-BPRE' for FireRed (USA)."""
        return self.core.game_code

    @property
    def game_title(self) -> str:
        return self.core.game_title

    # ---------- execution ----------

    def step(self, frames: int = 1) -> None:
        """Advance emulator by N frames, firing frame_hook periodically.

        The hook is called every frame_hook_interval frames so watch mode can
        stream mid-action frames (walking animation). It runs inside press()
        too, since press() calls step(), so a button hold produces a smooth
        sequence rather than one endpoint frame.
        """
        hook = self.frame_hook
        for _ in range(frames):
            self.core.run_frame()
            if hook is not None:
                self._frame_hook_counter += 1
                if self._frame_hook_counter >= self.frame_hook_interval:
                    self._frame_hook_counter = 0
                    hook()

    def press(
        self,
        button: str,
        hold_frames: int = 8,
        release_frames: int = 4,
        frame_skip: int = 0,
    ) -> None:
        """Press a button and release it."""
        button = button.lower()
        if button not in KEYS:
            raise ValueError(f"Invalid button: {button}. Valid: {sorted(KEYS)}")

        key = KEYS[button]
        self.core.add_keys(key)
        self.step(hold_frames)
        self.core.clear_keys(key)
        self.step(release_frames)
        if frame_skip > 0:
            self.step(frame_skip)

    # ---------- memory ----------

    def read_memory(self, address: int) -> int:
        """Read a single byte from memory."""
        return self.core.memory.u8[address]

    def read_memory_range(self, start: int, length: int) -> bytes:
        """Read a range of bytes from memory."""
        return bytes(self.core.memory.u8[start : start + length])

    def read_u16(self, address: int) -> int:
        """Read a little-endian 16-bit value. Gen 3 stores most fields this way."""
        return self.core.memory.u16[address]

    def read_u32(self, address: int) -> int:
        """Read a little-endian 32-bit value. Needed to dereference SaveBlock pointers."""
        return self.core.memory.u32[address]

    def read_pointer(self, address: int) -> int:
        """Dereference a pointer stored at `address`.

        FireRed keeps most save data behind SaveBlock1/SaveBlock2 pointers in
        IWRAM, which stay zero until the game boots past the intro.
        """
        return self.core.memory.u32[address]

    # ---------- save states ----------

    def save_state_bytes(self) -> bytes:
        """Serialize emulator state to bytes (for in-memory RL checkpoints)."""
        state = self.core.save_raw_state()
        if state is None:
            raise RuntimeError("mGBA failed to serialize state")
        return bytes(ffi.buffer(state))

    def load_state_bytes(self, data: bytes) -> None:
        """Restore emulator state from bytes produced by save_state_bytes()."""
        # load_raw_state calls len() on the buffer and compares it against
        # stateSize, so it needs a sized array - a cast pointer will not do,
        # and `struct GBASerializedState` is opaque in this cffi build.
        buf = ffi.new("unsigned char[%i]" % len(data))
        ffi.buffer(buf)[:] = data
        if not self.core.load_raw_state(buf):
            raise RuntimeError("mGBA rejected the save state (size mismatch?)")

    def save_state(self, path: str | Path) -> None:
        """Save emulator state to file."""
        Path(path).write_bytes(self.save_state_bytes())

    def load_state(self, path: str | Path) -> None:
        """Load emulator state from file."""
        self.load_state_bytes(Path(path).read_bytes())

    # ---------- video ----------
    def field_controls_locked(self) -> bool:
        """FireRed USA: sLockFieldControls, not a guessed no-movement test.

        ROM 0x08069940/4C/58 contains Lock/Unlock/ArePlayerFieldControlsLocked,
        all referencing 0x03000F9C. Confirmed against ordinary overworld (0)
        and active scientist dialogue (1) in saved runs.
        """
        return self.read_memory(0x03000F9C) == 1

    def navigation_ui_active(self) -> bool:
        # The captain's wall map runs its own callback without the field
        # lock byte. Verified by opening/closing that screen in a live save.
        return self.field_controls_locked() or self.read_u32(0x030030F4) == 0x080C08B5

    def forced_switch_pending(self) -> bool:
        """Engine party-menu mode, not a faint-count or timeout guess.

        gPartyMenu +8 is menuType; +11 is action. FireRed's IN_BATTLE=1
        and SEND_OUT=1 were confirmed at the Route 25 forced replacement.
        Ordinary field, item teaching, and voluntary SHIFT menus do not match.
        """
        return (self.read_u32(0x030030F4) == 0x0811EBA1
                and self.read_memory(0x0203B0A8) & 0xF == 1
                and self.read_memory(0x0203B0AB) == 1)


    def screenshot(self) -> np.ndarray:
        """Get current screen as numpy array (240x160 RGB)."""
        return np.array(self._image.to_pil().convert("RGB"))

    def get_screen_png(self) -> Optional[bytes]:
        """Get current screen as PNG bytes for transmission."""
        try:
            from io import BytesIO
            buffer = BytesIO()
            self._image.to_pil().convert("RGB").save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception:
            # Pillow not installed or other error
            return None

    # ---------- boot ----------

    _SAVEBLOCK1_PTR = 0x03005008
    _OPPOSITE_DIR = {"down": "up", "up": "down", "left": "right", "right": "left"}

    def _player_coords(self):
        """Raw (x, y) straight from SaveBlock1, or None pre-boot (pointer not
        yet allocated). Re-reads the pointer every call - it relocates every
        frame, see state.py's own DMA-protection note."""
        sb1 = self.read_pointer(self._SAVEBLOCK1_PTR)
        if not sb1:
            return None
        return (self.read_u16(sb1 + 0x00), self.read_u16(sb1 + 0x02))

    def _walk_step(self, direction: str) -> None:
        # First press only turns the character; the second one steps.
        self.press(direction, hold_frames=20, release_frames=8)
        self.press(direction, hold_frames=20, release_frames=8)

    def _confirm_overworld_control(self) -> bool:
        """The only trustworthy 'we have control' signal during a boot
        sequence: a round trip. Shared by boot_to_game and continue_from_title
        - both land here via an unpredictable number of intro/dialog presses.

        Naive checks all give false positives here:
          - State reads: continuing a save populates SaveBlock while still
            on the title screen.
          - One-way movement: the "Previously on your quest..." recap
            cutscene walks the player around on its own, so coordinates
            change while input is still being ignored.

        Moving one tile and then stepping back proves the game is obeying
        us - a cutscene will not reverse on command.
        """
        before = self._player_coords()
        if before is None:
            return False
        for d, back in self._OPPOSITE_DIR.items():
            self._walk_step(d)
            if self._player_coords() == before:
                continue  # blocked, or no control - try another direction
            self._walk_step(back)
            if self._player_coords() == before:
                return True
        return False

    def boot_to_game(self, state_reader=None, max_presses: int = 3000) -> bool:
        """
        Boot past the title screen and intro to a controllable overworld state,
        starting a BRAND NEW game (New Game, not Continue - see
        continue_from_title for loading an existing save).

        FireRed's intro differs from Pokemon Red's: it has a New Game menu, a
        long Oak monologue, gender selection, and name entry. Mashing A through
        name entry yields a default-ish name ("AAAA") rather than stalling.

        Party contents are not a usable completion signal: obtaining a starter
        needs real navigation that random input will not reliably achieve, so
        this lands the player in the overworld, not past the starter.

        Returns True if the game reached the overworld, else False.
        """
        # Start is only safe on the title screen; afterwards it opens the menu.
        TITLE_SCREEN_PRESSES = 60

        print("Booting FireRed (new game)...")
        self.step(60)

        presses = 0
        while presses < max_presses:
            for _ in range(8):
                if presses < TITLE_SCREEN_PRESSES and presses % 10 == 0:
                    self.press("start", hold_frames=5, release_frames=5)
                else:
                    self.press("a", hold_frames=5, release_frames=5)
                presses += 1

            if self._confirm_overworld_control():
                print(f"  Overworld control after ~{presses} presses.")
                self.step(30)
                return True

            if presses % 200 < 8 and presses > 8:
                print(f"  ... {presses} presses")

        print(f"  Boot sequence timed out after {max_presses} presses.")
        return False

    def continue_from_title(self, state_reader=None, max_presses: int = 5000) -> bool:
        """
        Boot to the title screen and select CONTINUE (not New Game), for a
        save file that already has real progress - e.g. one produced by
        playing manually in a standalone mGBA session and doing an in-game
        SAVE (the Start-menu SAVE option), not an emulator quicksave.

        That distinction matters: mGBA's own "Save State" feature (the
        F1-F10 quicksave slots) writes a PNG-embedded format that is NOT
        what Emulator.save_state/load_state (core.save_raw_state/
        load_raw_state) expect - verified directly: loading a real .ss1 file
        through load_state raises "mGBA rejected the save state (size
        mismatch?)". The in-game SAVE instead writes the plain, standard
        Game Boy cartridge .sav format, which __init__'s
        core.autoload_save() already reads automatically on construction (if
        load_save=True, the default) - so a manually-played save just needs
        the title screen navigated to CONTINUE, nothing state-file-specific
        at all. This is the ONLY reliable way to bring in progress from an
        independent mGBA session.

        The title screen only shows CONTINUE (as its first, already-
        highlighted option) when a non-empty save exists next to the ROM -
        a blank/new .sav shows NEW GAME instead and this will hang pressing
        A into nothing useful. Don't call this without a real save in place.

        Returns True once overworld control is confirmed (see
        _confirm_overworld_control - a naive state read gives false
        positives here, same as boot_to_game).
        """
        TITLE_SCREEN_PRESSES = 60

        print("Continuing FireRed from an existing save...")
        self.step(60)

        presses = 0
        while presses < TITLE_SCREEN_PRESSES:
            self.press("start", hold_frames=5, release_frames=5)
            presses += 1
        # CONTINUE is the first, already-highlighted menu item - one A press
        # selects it.
        self.press("a", hold_frames=5, release_frames=5)
        presses += 1

        # Continuing a save plays a "Previously on your quest..." recap
        # cutscene AND (verified live via screenshot this session) can land
        # the player inside a building with a MULTI-MESSAGE NPC dialogue
        # chain already open (verified: a save made in the Cable Club showed
        # "Welcome to the POKeMON CABLE CLUB." still on screen after 900
        # presses of mostly-A mashing, and needed ~1400 of mostly-B mashing to
        # fully clear) - neither the recap nor any dialog is something
        # boot_to_game's New Game path ever encounters (a fresh game has no
        # recap and starts in an empty bedroom with nobody to talk to).
        # VERIFIED LIVE: sending _confirm_overworld_control's own directional
        # round-trip presses while a dialog box is still actively rendering
        # text reliably native-crashes the emulator core (a real segfault,
        # not a Python exception). Two fixes from what was tried and measured
        # live, both real: (1) B, not A, is what actually clears a multi-
        # message NPC dialogue chain here - matches this project's own
        # established lesson elsewhere (escape_battle/_clear_stuck_dialog):
        # A can select into a submenu or confirm something unintended, B only
        # ever dismisses. (2) the settle budget needs to be large enough for
        # a WHOLE dialogue chain, not just a short recap - measured at ~1400
        # presses to fully clear the Cable Club case; RECAP_SETTLE_PRESSES is
        # kept comfortably past that, since the cost of settling too long is
        # nothing (a few more harmless B presses) but the cost of settling
        # too little is a native crash, not a graceful failure.
        RECAP_SETTLE_PRESSES = 1800
        while presses < RECAP_SETTLE_PRESSES:
            self.press("b", hold_frames=5, release_frames=5)
            presses += 1
            if presses % 200 < 8 and presses > 8:
                print(f"  ... {presses} presses (settling the recap/dialogue)")

        # An extra plain settle (no button held) between the recap-mashing
        # above and the first directional round-trip check below. Every
        # manual reproduction of the crash that inserted ANY extra frames
        # here (a print+flush's I/O latency in an earlier debug script,
        # this step() call) did not crash across many attempts; every one
        # that went straight from the last "a"/"b" press into the
        # directional check did, 13/13. Root cause not confirmed (no gdb/
        # core-dump tooling in this environment - see the module docstring
        # on this method and scripts/continue_from_save_to_state.py for the
        # full investigation trail), but this is cheap, safe, and empirically
        # closes the gap that reproduced it.
        self.step(120)

        while presses < max_presses:
            for _ in range(8):
                self.press("a", hold_frames=5, release_frames=5)
                presses += 1

            if self._confirm_overworld_control():
                print(f"  Overworld control after ~{presses} presses.")
                self.step(30)
                return True

            if presses % 200 < 8 and presses > 8:
                print(f"  ... {presses} presses")

        print(f"  Continue sequence timed out after {max_presses} presses.")
        return False

    def send_out_healthy(self, party_hp) -> bool:
        """Answer the forced "Choose a POKEMON" prompt after a faint.

        When the active Pokemon faints the game demands a replacement. That
        screen has no RUN option and B does not cancel it, so the normal escape
        sequence mashes against it forever - measured as a permanent freeze,
        0 moves for thousands of steps.

        `party_hp` returns current HP per party slot, which is enough to pick a
        healthy replacement without reading the menu.
        """
        hps = list(party_hp() or ())
        target = next((i for i, hp in enumerate(hps) if hp > 0), None)
        if target is None:
            return False  # whiteout - nothing to send out

        # NOTHING HAS FAINTED -> there is no replacement to send, and the one
        # this method would pick is the Pokemon ALREADY OUT.
        #
        # `target` is "first slot with HP > 0", and battle.active_slot defines
        # the active battler with the identical expression - deliberately, so
        # the two stay in sync. The consequence is that when no member has
        # fainted the two ALWAYS name the same slot, and selecting it earns
        # "<name> is already in battle!" with the party screen still open.
        # Nothing here closes it, HP therefore never moves, and
        # harness._battle_watchdog reads the frozen fight as a stale flag -
        # which disables the only handler that could have pressed B. Live,
        # screenshot-confirmed on MT MOON 1F (17,17): a real trainer battle,
        # ZUBAT alive at 28/28, all six party members healthy, the party
        # screen stuck on "MANKEY is already in battle!" for the whole budget.
        #
        # So back out instead of selecting. B is safe here specifically
        # BECAUSE this is not the forced-switch screen (which B cannot
        # cancel - see this method's docstring): with nobody fainted the game
        # is not demanding a replacement, so B dismisses the message and
        # closes the menu, returning control to the battle. Returning False
        # tells the caller no switch happened.
        if not any(hp == 0 for hp in hps):
            for _ in range(8):
                self.press("b", hold_frames=6, release_frames=5)
            self.step(10)
            return False

        # Clear any lingering "<name> fainted!" text before touching the
        # cursor at all. Live-confirmed (2026-08-31, screenshot): a stray
        # faint message can still be showing when this is called - directly
        # pressing up/left/down against a text box does nothing (only A/B
        # advance text), so every one of those presses was wasted and the
        # eventual A/A landed on whatever screen happened to result instead
        # of the party-select screen, leaving it stuck. B is the safe key
        # everywhere else in this file for exactly this reason (advances
        # text, never selects anything) - matches escape_battle/
        # fight_with_move's own priming, and is harmless here even when no
        # text is showing (B does not cancel the party-select screen once
        # reached, per this method's own docstring, so extra presses before
        # it are simply absorbed).
        for _ in range(10):
            self.press("b", hold_frames=6, release_frames=5)
        self.step(10)

        # Drive the cursor to slot 0, then down to the target.
        #
        # This screen is TWO COLUMNS, not one list: slot 0 is a large card on
        # the LEFT, slots 1-5 stack in a column on the right. UP therefore
        # normalises to SLOT 1 (the top of that column), NOT slot 0 - so the
        # old "UP x6 then DOWN x target" overshot by exactly one every time.
        #
        # Verified live, one press at a time with a screenshot after each
        # (scripts/_party_screen_layout_probe.py): after UP x6 the cursor sits
        # in the right column; one LEFT moves it onto the slot-0 card; and
        # from there DOWN x2 lands on slot 2 - exactly the target. LEFT is
        # what reaches slot 0; UP never does.
        #
        # The consequence of the old math was not a mis-pick but a HANG: with
        # first-healthy = slot 2 it selected slot 3, a FAINTED Pokemon, the
        # game answered "<name> has no energy left to battle!", and the prompt
        # came straight back - forever. Seen live burning a whole 600-step
        # task budget on Route 3.
        for _ in range(6):
            self.press("up", hold_frames=6, release_frames=5)
        for _ in range(2):
            self.press("left", hold_frames=6, release_frames=5)
        for _ in range(target):
            self.press("down", hold_frames=6, release_frames=5)
        # A opens the slot's menu, whose first entry is SEND OUT / SHIFT.
        self.press("a", hold_frames=8, release_frames=6)
        self.step(10)
        self.press("a", hold_frames=8, release_frames=6)
        self.step(30)
        return True

    # B presses needed to get from an encounter trigger to the battle menu.
    #
    # Measured by screenshotting every 5 presses through a Route 2 encounter:
    # the intro runs "Wild PIDGEY appeared!" then "Go! MANKEY!" plus the
    # send-out animation, and "What will MANKEY do?" with the FIGHT/BAG/
    # POKEMON/RUN menu first appears at 30. It is stable from 30 through 60.
    #
    # The previous value of 10 meant the first attempt of any battle sequence
    # was always spent on the intro, with every menu keypress eaten advancing
    # text. escape_battle survived that only because it retries; a
    # single-pass sequence does not.
    BATTLE_MENU_PRIMING_PRESSES = 30

    # Priming presses for the SECOND and later attempts of a retry loop.
    #
    # The 30 above exist to sit through the battle intro. Once one attempt has
    # been made the intro is long over, and a retry only has to clear the
    # failed-escape message or the opponent's turn - so re-priming the full 30
    # is pure waste. Measured frame breakdown of one escape_battle attempt:
    #
    #   priming 30 x B      330 frames   63.2%
    #   settle               20 frames    3.8%
    #   menu navigation      84 frames   16.1%
    #   outcome clear 8 x B  88 frames   16.9%
    #   total               522 frames
    #
    # and a real escape takes ~2.7 attempts (1394 frames), so the repeat
    # priming dominates the whole call.
    BATTLE_MENU_RETRY_PRESSES = 10

    # The Pokemon Center 1F counter, verified from RAM inside Pewter City's
    # (scripts/_center_recon and the walkable grid it dumped): the counter is
    # the unwalkable row y=3 spanning x=4..10, the nurse stands behind it at
    # (7, 2), and (7, 4) is the walkable tile directly in front. Every
    # FireRed Pokemon Center 1F shares one layout, but heal_at_counter still
    # CHECKS for a live NPC on NURSE_TILE before pressing anything rather
    # than trusting that.
    NURSE_TILE = (7, 2)
    NURSE_STAND_TILE = (7, 4)

    def teach_cut_empty_slot(self, read_state) -> bool:
        """Teach HM01 to a compatible member with space, verifying the move.

        Menu addresses are FireRed USA 1.0, verified by cursor changes and
        screenshots. Refuse a full moveset so this cannot erase a battle move.
        The supported species below are checked against pret's TM/HM data.
        """
        state = read_state()
        if any(any(move == 15 for move, _ in p.moves) for p in state.party):
            return True
        compatible = {'RATTATA', 'RATICATE', 'CHARMANDER', 'CHARMELEON', 'CHARIZARD'}
        slot = next((i for i, p in enumerate(state.party)
                     if p.species_name in compatible and any(m == 0 for m, _ in p.moves)), None)
        if state.in_battle or state.items.get(339, 0) < 1 or slot is None:
            return False
        def key(button):
            self.press(button, 8, 12)
            self.step(120)
        try:
            for _ in range(5):
                key('b')
            key('start')
            for _ in range(9):
                cursor = self.read_memory(0x020370F4)
                if cursor == 2:
                    break
                key('up' if cursor > 2 else 'down')
            key('a')
            if self.read_u32(0x030030F4) != 0x08107EE1:
                return False
            for _ in range(3):
                if self.read_u16(0x0203AD02) == 1:  # key-items pocket
                    break
                key('left')
            if self.read_u16(0x0203AD02) != 1:
                return False
            sb1 = self.read_u32(0x03005008)
            items = [self.read_u16(sb1 + 0x3B8 + i * 4) for i in range(30)]
            if 364 not in items:
                return False
            target = items.index(364)
            for _ in range(31):
                cursor = self.read_u16(0x0203AD06) + self.read_u16(0x0203AD0C)
                if cursor == target:
                    break
                key('up' if cursor > target else 'down')
            key('a')
            key('a')  # OPEN TM CASE
            if self.read_u32(0x030030F4) != 0x08131865:
                return False
            # HM01 sorts first. List menus clamp at the first row.
            for _ in range(sum(1 for item in state.items if 289 <= item <= 346) + 1):
                key('up')
            key('a')
            key('a')  # USE -> party selector
            if self.read_u32(0x030030F4) != 0x0811EBA1:
                return False
            for _ in range(8):
                cursor = self.read_memory(0x0203B0A9)
                if cursor == slot:
                    break
                key('up' if cursor > slot else 'down')
            for _ in range(12):
                if any(m == 15 for m, _ in read_state().party[slot].moves):
                    return True
                key('a')
            return False
        finally:
            for _ in range(8):
                key('b')

    def set_party_lead(self, slot, party_species) -> bool:
        """Move an overworld party member into slot zero using SWITCH.

        FireRed 1.0 menu cursors were located by controlled 0/1/2/1 menu
        movements and checked against screenshots. No party RAM is written.
        """
        before = list(party_species())
        if not 0 <= slot < len(before):
            return False
        if slot == 0:
            return True
        for _ in range(4):
            self.press('b', 8, 12)
        self.step(120)
        self.press('start', 8, 12)
        self.step(100)
        for _ in range(9):
            cursor = self.read_memory(0x020370F4)
            if cursor == 1:  # POKEMON, with Pokedex present
                break
            self.press('up' if cursor > 1 else 'down', 8, 12)
        self.press('a', 8, 12)
        self.step(180)
        if self.read_u32(0x030030F4) != 0x0811EBA1:
            return False  # CB2_UpdatePartyMenu was not reached
        for _ in range(8):
            cursor = self.read_memory(0x0203B0A9)
            if cursor == slot:
                break
            self.press('up' if cursor > slot else 'down', 8, 12)
        self.press('a', 8, 12)
        self.step(60)
        self.press('down', 8, 12)  # SUMMARY -> SWITCH
        self.press('a', 8, 12)
        self.step(60)
        for _ in range(slot):
            self.press('up', 8, 12)
        self.press('a', 8, 12)
        self.step(180)
        for _ in range(4):
            self.press('b', 8, 12)
        self.step(60)
        after = list(party_species())
        return bool(after) and after[0] == before[slot]

    def heal_at_counter(self, party_hp, player_xy, face_up, max_settle: int = 60,
                        party_ready=None) -> bool:
        """Talk to the Pokemon Center nurse and rest the party.

        Confirm the nurse dialogue with A until the supplied readiness check
        observes healing. The harness then dismisses closing text with B.
        Two A presses were insufficient: the second often only finished
        printing the welcome text, and subsequent B cancelled the yes/no prompt.

        Callables, not a StateReader, for the same reason as escape_battle
        (state.py imports this module):
          `party_hp`  -> [(current, max), ...] for the party
          `player_xy` -> (x, y) in map coordinates
          `face_up`   -> press up once so the player faces the counter

        Returns True only when RAM says every party member is at full HP -
        the actual goal state - and False otherwise. It never reports success
        from "the buttons were pressed".
        """
        def _full():
            if party_ready is not None:
                return party_ready()
            hp = party_hp()
            return bool(hp) and all(cur >= mx for cur, mx in hp)

        if player_xy() != self.NURSE_STAND_TILE:
            return False

        face_up()
        # The welcome text may consume more than two A presses. Poll the
        # actual HP result and leave time for each text/animation stage.
        # B at the yes/no prompt cancels healing, so it is only used after
        # the heal is observed, never as a substitute for confirmation.
        for _ in range(max_settle):
            if _full():
                return True
            self.press("a", hold_frames=6, release_frames=6)
            self.step(90)
        return _full()

    def escape_battle(self, is_in_battle, can_flee=None, party_hp=None,
                      max_attempts: int = 8) -> bool:
        """Flee a wild battle by selecting RUN.

        B does not flee in Pokemon - the battle menu is a 2x2 grid:

            FIGHT     BAG
            POKEMON   RUN

        so escaping means moving the cursor to RUN and pressing A. Directional
        input during a battle moves that cursor, not the player, which is why
        a walker that only presses B and directions stays stuck indefinitely.

        Running can fail on any given attempt (it is a speed check), hence the
        retries. Trainer battles cannot be fled at all, so this returns False
        rather than looping forever.

        `is_in_battle` and `can_flee` are passed in as callables to avoid
        importing StateReader here (state.py already imports this module).
        `can_flee` should report False for trainer and Safari Zone battles,
        where RUN is unavailable and retrying only feeds the opponent turns.

        Returns True if the battle ended, False if still in battle (including
        the case where fleeing was never possible).
        """
        for attempt in range(max_attempts):
            if not is_in_battle():
                return True
            if can_flee is not None and not can_flee():
                # Trainer or Safari battle - no amount of retrying will work.
                return False

            # How many party members were already fainted BEFORE this
            # attempt - lets the faint check below tell "someone fainted
            # THIS attempt" from "the party has always had a mix of fainted/
            # healthy members" (see that check's own comment for the bug
            # this prevents). Counted rather than tracking one specific
            # "active" slot on purpose: this executor's own "active = first
            # healthy slot" convention (battle.active_slot) is only a
            # heuristic - the real in-game active battler is tracked
            # separately from party array order, and a multi-Pokemon trainer
            # fight can legitimately have that heuristic point at the wrong
            # slot. A plain fainted-count comparison needs no assumption
            # about WHICH slot the game currently has out, only whether the
            # total number of faints just went up.
            hp_before = list(party_hp() or ()) if party_hp is not None else []
            fainted_before = sum(1 for hp in hp_before if hp == 0)

            # Get to a known state first. A fixed key sequence fired blindly
            # lands mid-dialogue ("Wild WEEDLE used STRING SHOT!") and the
            # presses are eaten advancing text instead of moving the cursor.
            # B is the safe key for this: it advances text and backs out of
            # submenus, but never selects anything. After enough of them the
            # main battle menu is showing with the cursor on FIGHT.
            primes = (self.BATTLE_MENU_PRIMING_PRESSES if attempt == 0
                      else self.BATTLE_MENU_RETRY_PRESSES)
            for _ in range(primes):
                self.press("b", hold_frames=6, release_frames=5)
            self.step(20)
            if not is_in_battle():
                return True

            # FIGHT -> POKEMON -> RUN, settling between presses.
            self.press("down", hold_frames=8, release_frames=6)
            self.step(6)
            self.press("right", hold_frames=8, release_frames=6)
            self.step(6)
            self.press("a", hold_frames=8, release_frames=6)
            self.step(30)

            # Clear the outcome message ("Got away safely!" or the failure
            # text plus the opponent's turn) - again with B, not A.
            for _ in range(8):
                self.press("b", hold_frames=6, release_frames=5)

            # Still stuck with a fainted party member? The game is probably
            # holding us on the forced replacement prompt, which the sequence
            # above cannot dismiss. Send something out, then retry fleeing.
            #
            # Trigger ONLY when the fainted count went UP this attempt - a
            # genuine, NEW faint. Live bug (2026-08-31, screenshot-
            # confirmed): the old condition ("the party has any fainted AND
            # any healthy member") stays permanently true for the rest of a
            # battle once a single party member has ever fainted - so once
            # the sole survivor's own slot was assumed "active", this fired
            # on EVERY subsequent attempt even though nothing new happened,
            # and send_out_healthy tried to "switch into" the Pokemon
            # already on the field, which the game refuses - the party
            # screen never advances. A first attempt at fixing this tracked
            # one specific "active" slot (first healthy, this executor's own
            # convention) instead of a count, and STILL missed a real,
            # different multi-Pokemon battle where that convention pointed
            # at the wrong slot - the fainted-count comparison needs no
            # assumption about which slot the game currently has out.
            if party_hp is not None and is_in_battle():
                hps = list(party_hp() or ())
                fainted_now = sum(1 for hp in hps if hp == 0)
                if fainted_now > fainted_before:
                    self.send_out_healthy(party_hp)

        return not is_in_battle()

    def attempt_catch(self, is_in_battle, party_size, ball_count,
                      max_attempts: int = 6) -> bool:
        """Throw Poke Balls at a wild Pokemon until it is caught or they run out.

        Same 2x2 battle menu as escape_battle, but the target is BAG rather
        than RUN:

            FIGHT     BAG
            POKEMON   RUN

        The cursor is driven there explicitly (UP then RIGHT), never assumed -
        it persists between battles, and assuming it hung every trainer battle
        in fight_with_move.

        The bag opens on the ITEMS pocket, which holds potions and antidotes,
        NOT balls. Left/Right switch pockets, and the in-battle order is

            ITEMS -> KEY ITEMS -> POKE BALLS

        so reaching the balls takes TWO right presses. One lands on KEY ITEMS,
        where A selects a Teachy TV and throws nothing.

        Blind key counting does not work here. The battle intro - the
        encounter animation, "Wild PIDGEY appeared!", "Go! MANKEY!" and the
        send-out - varies in length between encounters, and any keypress
        landing during it is eaten advancing text rather than moving the
        cursor. Screenshots of one encounter showed the menu appearing at 30 B
        presses; another was still on "Go! MANKEY!" at the same count.

        So this uses a real signal instead: the bag's ball count drops the
        instant a ball is actually thrown. If it has not dropped, the sequence
        never reached the POKE BALLS pocket and the attempt is retried with
        the menu now closer to ready. Success is then measured by the party
        growing - a failed throw ends nothing, and the target fainting ends
        the battle without a catch.

        `is_in_battle`, `party_size` and `ball_count` are callables for the
        same reason as in escape_battle: state.py already imports this module.

        Returns True if the party grew.
        """
        # An attempt is not the same as a throw: attempts are also spent on
        # "the menu was not ready yet" retries, and after a failed throw the
        # opponent's turn produces more text to clear. Budgeting 3 attempts
        # left room for only one ball per encounter. The loop is bounded by
        # the ball count regardless, and the full-party case - the one that
        # actually caused a hang - is excluded by is_catchable_battle before
        # this is ever called, so a larger budget costs nothing when there is
        # nothing to throw.
        start_party = party_size()

        for _ in range(max_attempts):
            if not is_in_battle():
                break
            if ball_count() <= 0:
                break

            balls_before = ball_count()

            # Full priming on EVERY attempt here, unlike escape_battle.
            # Trimming retries to BATTLE_MENU_RETRY_PRESSES threw more balls
            # (16/16 vs 12/12) but caught nothing across 27 throws, where the
            # full-priming version caught 2 of 12. A full-HP Pidgey with a
            # plain Poke Ball is roughly a 33% capture in Gen 3, so 0/27 is a
            # ~3e-5 outcome - the shortened gap evidently starts the next
            # throw before the previous one has finished resolving.
            for _ in range(self.BATTLE_MENU_PRIMING_PRESSES):
                self.press("b", hold_frames=6, release_frames=5)
            self.step(20)
            if not is_in_battle():
                break

            # Drive the cursor to BAG rather than assuming it sits on FIGHT.
            # A single RIGHT is only correct from FIGHT: the cursor PERSISTS
            # between battles, and escape_battle leaves it on RUN, from which
            # RIGHT does nothing (no wrap) and the following A selects RUN -
            # fleeing instead of throwing a ball. From POKEMON it is worse:
            # RIGHT lands ON RUN. This is the same class of bug that hung
            # every trainer battle in fight_with_move (see the comment there);
            # escape_battle only escaped it by luck, because DOWN+RIGHT
            # happens to reach RUN from all four cells.
            #
            # UP then RIGHT reaches BAG from any cell; twice each is harmless
            # at an edge and covers a missed input.
            for _ in range(2):
                self.press("up", hold_frames=8, release_frames=6)
            for _ in range(2):
                self.press("right", hold_frames=8, release_frames=6)
            self.step(10)
            self.press("a", hold_frames=8, release_frames=6)
            self.step(40)

            # ITEMS -> KEY ITEMS -> POKE BALLS, then select the first entry.
            self.press("right", hold_frames=8, release_frames=6)
            self.step(20)
            self.press("right", hold_frames=8, release_frames=6)
            self.step(20)
            self.press("a", hold_frames=8, release_frames=6)
            self.step(30)
            self.press("a", hold_frames=8, release_frames=6)
            self.step(60)

            if ball_count() >= balls_before:
                # Nothing was thrown - the presses were still being eaten by
                # the intro. Back out cleanly and try again.
                for _ in range(12):
                    self.press("b", hold_frames=6, release_frames=5)
                self.step(20)
                continue

            # A ball was thrown. The wobble animation plus "Gotcha!" or
            # "it broke free!" is long, and a successful catch adds a
            # nickname prompt - cleared with B so it is declined rather than
            # opening the naming keyboard.
            for _ in range(30):
                self.press("b", hold_frames=6, release_frames=5)
            self.step(30)

            if party_size() > start_party:
                return True

        return party_size() > start_party

    # Evolution scene (src/evolution_scene.c, pinned pokefirered c75f352).
    # Both addresses read identically from two independent frozen runs
    # (seeds 7 and 42, 2026-09-21): gMain.callback2 is CB2_EvolutionSceneUpdate
    # and gTasks[0] runs Task_EvolutionScene. gMain.inBattle stays set for the
    # whole scene, so every battle and stale-flag path believes it is in a
    # battle with all enemies fainted - and those paths press B.
    EVOLUTION_CB2 = 0x080CE711
    EVOLUTION_TASK_FUNC = 0x080CE8DD
    TASKS = 0x03005090
    TASK_SIZE = 0x28

    @staticmethod
    def evolution_key(task_data) -> str:
        """The only key that advances the evolution scene without harm.

        B held while the sprites cycle (EVOSTATE_WAIT_CYCLE_MON_SPRITE) CANCELS
        the evolution; A is ignored there and advances every text box, so A is
        the default. The one exception is the "Delete a move?" yes/no, where A
        (cursor starts on YES) opens the move-forget summary: B answers NO,
        then A answers YES to "Stop learning?", so a move is never deleted.
        """
        EVOSTATE_REPLACE_MOVE, MVSTATE_HANDLE_YES_NO, MVSTATE_SHOW_MOVE_SELECT = 22, 4, 5
        if (task_data is not None and task_data[0] == EVOSTATE_REPLACE_MOVE
                and task_data[6] == MVSTATE_HANDLE_YES_NO
                and task_data[7] == MVSTATE_SHOW_MOVE_SELECT):
            return 'b'
        return 'a'

    def evolution_scene_active(self) -> bool:
        return self.read_u32(0x030030F4) == self.EVOLUTION_CB2

    def advance_evolution_scene(self) -> bool:
        """Press one safe key in an active evolution scene; False if none is up."""
        if not self.evolution_scene_active():
            return False
        data = None
        for i in range(16):
            base = self.TASKS + i * self.TASK_SIZE
            if self.read_u32(base) == self.EVOLUTION_TASK_FUNC and self.read_memory(base + 4):
                raw = self.read_memory_range(base + 8, 32)
                data = [int.from_bytes(raw[k:k + 2], 'little', signed=True) for k in range(0, 32, 2)]
                break
        self.press(self.evolution_key(data), 8, 12)
        self.step(30)
        return True

    def resolve_move_learning(self, replacement_slot: int) -> bool:
        """Own the entire level-up learning script, including both yes/no boxes.

        FireRed script PC and summary cursor verified against saved Quick
        Attack prompts. B at the first question declines learning; B at the
        stop-learning question returns to the first. Never let battle-menu
        priming run while these scripts own input. A callable selects the
        replacement only after the summary identifies the actual XP recipient.
        """
        if not self.read_memory(0x03003529) & 2:
            return False
        handled = False
        for _ in range(90):
            pc = self.read_u32(0x02023D74)  # gBattlescriptCurrInstr
            if not 0x081D8A1B <= pc < 0x081D8A63:
                return handled
            handled = True
            if self.read_u32(0x030030F4) == 0x08137EE9:
                self.step(120)  # finish summary initialization/fade
                slot = replacement_slot() if callable(replacement_slot) else replacement_slot
                if slot not in range(4):
                    return True  # unresolved selection must not become a FIGHT input
                cursor = self.read_memory(0x0203B16D)
                if cursor not in range(5):
                    return True
                for _ in range((slot - cursor) % 5):
                    self.press('down', 8, 12)
                self.press('a', 8, 12)
                self.step(150)
            elif pc == 0x081D8A3B:  # yesnoboxstoplearningmove: NO, keep learning
                self.press('b', 1, 20)
            elif pc == 0x081D8A2C:  # yesnoboxlearnmove: YES
                self.press('up', 1, 12)
                self.press('a', 1, 20)
            else:
                self.press('a', 1, 20)
        return handled

    def fight_with_move(self, move_slot: int, is_in_battle, party_hp=None,
                        max_attempts: int = 6, replacement_slot=None) -> bool:
        """Select and use the FIGHT menu's move at `move_slot` (0-3): a real
        attack, not the A-mash every trainer/Safari battle used before this.

        Same 2x2 grid as escape_battle/attempt_catch for the main menu
        (FIGHT/BAG/POKEMON/RUN). The cursor is driven to FIGHT explicitly
        rather than assumed - it persists between battles, and escape_battle
        leaves it on RUN, which used to hang every trainer battle fought after
        a wild flee (see the comment at that code). The move-select screen
        FIGHT opens is laid out the same way - VERIFIED live via screenshot
        ("SCRATCH / LEER" top row, "LOW KICK / KARATE CHOP" bottom row, cursor
        starting on slot 0):

            slot0     slot1
            slot2     slot3

        so reaching slot i takes RIGHT if i is odd, DOWN if i >= 2, then A.

        One call plays roughly one turn: select the move, sit through the
        animation and outcome text (damage, "It's super effective!", the
        opponent's turn), and - if the active Pokemon fainted - send out the
        next healthy one via send_out_healthy, the same forced-switch handler
        escape_battle relies on. Returns True if it acted (the caller should
        re-read state), False if the battle was already over.

        Not yet stress-tested across many real battles the way escape_battle's
        retry count was tuned - `max_attempts` gives the same safety net for a
        menu that was not ready yet (a longer intro, mid-animation), but the
        retry could in principle re-navigate into a different menu state than
        intended. Acceptable for a first version; tighten if that is ever
        observed to fire.
        """
        if not is_in_battle():
            return False
        for attempt in range(max_attempts):
            if replacement_slot is not None and self.resolve_move_learning(replacement_slot):
                return True
            if not is_in_battle():
                return True

            # How many party members were already fainted BEFORE this
            # attempt - see the matching comment in escape_battle for why a
            # count, not one specific "active" slot, is what the faint check
            # below needs.
            hp_before = list(party_hp() or ()) if party_hp is not None else []
            fainted_before = sum(1 for hp in hp_before if hp == 0)

            primes = (self.BATTLE_MENU_PRIMING_PRESSES if attempt == 0
                      else self.BATTLE_MENU_RETRY_PRESSES)
            for _ in range(primes):
                if replacement_slot is not None and self.resolve_move_learning(replacement_slot):
                    return True
                self.press("b", hold_frames=6, release_frames=5)
            self.step(20)
            if not is_in_battle():
                return True

            # Drive the cursor to FIGHT rather than ASSUMING it is there.
            # It very often is not: escape_battle deliberately moves it to RUN
            # (bottom-right) to flee wild encounters, and that position
            # PERSISTS into the next battle. Priming is B presses, which
            # dismiss text but never move the cursor - so a trainer battle
            # entered after any wild flee opens with the cursor on RUN, this
            # A press selects RUN, the game answers "no running from a trainer
            # battle!", and the menu comes back with the cursor still on RUN.
            # Forever.
            #
            # Diagnosed from a screenshot of the real hang on Route 3
            # (runs/_r3_battle_final.png): cursor on RUN against a trainer's
            # Rattata, with our HP, the enemy's HP and even the move's PP all
            # frozen across 25 consecutive steps - the move was never once
            # executed. This burned the entire 600-step task budget in every
            # multi-seed run and was the real "Route 4 wall".
            #
            # The menu is a 2x2 grid (FIGHT/BAG over POKEMON/RUN), so UP then
            # LEFT reaches FIGHT from any of the four cells; pressing each
            # twice is harmless (a direction at the edge is a no-op) and
            # covers a missed input.
            for _ in range(2):
                self.press("up", hold_frames=8, release_frames=6)
            for _ in range(2):
                self.press("left", hold_frames=8, release_frames=6)
            self.step(6)

            # Open FIGHT.
            self.press("a", hold_frames=8, release_frames=6)
            self.step(20)
            if replacement_slot is not None and self.resolve_move_learning(replacement_slot):
                return True

            # Navigate to the chosen move slot.
            # This cursor remembers the LAST MOVE, independently of the main
            # menu cursor. Mt. Moon (5,10): requested slot 0 (Scratch), but
            # the cursor stayed on slot 2 (Ember, 0 PP), so no turn happened.
            # Anchor the move grid before applying the requested offset.
            for _ in range(2):
                self.press("up", hold_frames=8, release_frames=6)
            for _ in range(2):
                self.press("left", hold_frames=8, release_frames=6)
            if move_slot in (1, 3):
                self.press("right", hold_frames=8, release_frames=6)
                self.step(6)
            if move_slot in (2, 3):
                self.press("down", hold_frames=8, release_frames=6)
                self.step(6)
            self.press("a", hold_frames=8, release_frames=6)
            self.step(40)

            # Clear the outcome text with B, never A - same reasoning as
            # escape_battle/attempt_catch: A would confirm whatever the cursor
            # happens to be on in a menu state we have not verified.
            for _ in range(20):
                if replacement_slot is not None and self.resolve_move_learning(replacement_slot):
                    return True
                self.press("b", hold_frames=6, release_frames=5)
            self.step(10)

            # A faint forces the "choose a POKEMON" prompt, which nothing
            # above can dismiss. Trigger ONLY when the fainted count went UP
            # this attempt - see escape_battle's matching comment for the
            # real, live, screenshot-confirmed bug this fixes (2026-08-31,
            # two rounds: the party-wide condition stayed true for the rest
            # of the battle once any member had ever fainted; tracking one
            # specific "active" slot instead was still wrong for a
            # multi-Pokemon battle where that slot heuristic didn't match
            # the game's real active battler).
            if party_hp is not None and is_in_battle():
                hps = list(party_hp() or ())
                fainted_now = sum(1 for hp in hps if hp == 0)
                if fainted_now > fainted_before:
                    self.send_out_healthy(party_hp)
                    self.step(10)

            if not is_in_battle():
                return True

        return not is_in_battle()

    def close(self) -> None:
        """Clean up emulator."""
        self.core = None
        self._image = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

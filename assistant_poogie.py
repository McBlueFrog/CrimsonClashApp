import os
import json
import io
import csv
import discord
import shutil
from discord import app_commands
from discord.ext import commands
from pathlib import Path
from datetime import datetime
from typing import Union
from dotenv import load_dotenv

from ocr import PlayerData, process_image, make_rec_only_ocr, ANCHOR_ROIS

load_dotenv()

TOKEN = os.getenv("DISCORD_TOKEN")
if not TOKEN:
    raise SystemExit("DISCORD_TOKEN not found in .env")

OWNER_ID = int(os.getenv("OWNER_ID", "0"))
GUILD_ID = int(os.getenv("GUILD_ID", "0"))

ALL_ROUNDS = {1, 2, 3, 4}
REQUIRED_CATEGORIES = {"main_stats", "extended_stats", "visages"}

SAVE_DIR = Path("./received")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = Path("./config.json")
DB_PATH = Path("./clash_db.json")

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)


def load_json(path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

SUMMARY_CATEGORIES = [("main_stats", "Main stats"), ("visages", "Visage"), ("buddy", "Buddy")]


def format_submission_summary(categories, rounds):
    rounds_str = ", ".join(str(r) for r in sorted(rounds))
    lines = [f"Submission processed and saved for rounds: {rounds_str}, pleae double check if they are correct"]
    for key, label in SUMMARY_CATEGORIES:
        fields = categories.get(key)
        if not fields:
            continue
        lines.append(f"\n**{label}**")
        for k, v in fields.items():
            if v in ("", None):
                continue
            lines.append(f"- **{k.replace('_', ' ').title()}:** {v}")
    return "\n".join(lines)


CONFIG = load_json(CONFIG_PATH, {"input_channel_id": None, "output_channel_id": None})
DB = load_json(DB_PATH, {})

rec_model = None


def is_owner(interaction: discord.Interaction) -> bool:
    return OWNER_ID == 0 or interaction.user.id == OWNER_ID


async def resolve_channel(channel_id):
    if not channel_id:
        return None
    ch = bot.get_channel(channel_id)
    if ch is not None:
        return ch
    try:
        return await bot.fetch_channel(channel_id)
    except (discord.NotFound, discord.Forbidden):
        return None


@bot.event
async def on_ready():
    global rec_model
    print(f"Logged in as {bot.user} (id={bot.user.id})")
    rec_model = make_rec_only_ocr()
    print("OCR model loaded")

    try:
        if GUILD_ID:
            synced = await bot.tree.sync(guild=discord.Object(id=GUILD_ID))
            print(f"Synced {len(synced)} slash command(s) to guild {GUILD_ID}")
        else:
            synced = await bot.tree.sync()
            print(f"Synced {len(synced)} slash command(s) globally")
    except Exception as e:
        print(f"Slash command sync failed: {e}")


@bot.tree.command(name="input-channel", description="Set the channel or thread where submissions are accepted")
@app_commands.describe(channel="The channel or thread to accept submissions from")
@app_commands.default_permissions(manage_channels=True)
async def input_channel(
    interaction: discord.Interaction,
    channel: Union[discord.TextChannel, discord.Thread],
):
    if not is_owner(interaction):
        await interaction.response.send_message("Only the bot owner can do this.", ephemeral=True)
        return
    CONFIG["input_channel_id"] = channel.id
    save_json(CONFIG_PATH, CONFIG)
    await interaction.response.send_message(f"Input channel set to {channel.mention}", ephemeral=True)


@bot.tree.command(name="output-channel", description="Set the channel or thread where the bot posts results")
@app_commands.describe(channel="The channel or thread to post results to")
@app_commands.default_permissions(manage_channels=True)
async def output_channel(
    interaction: discord.Interaction,
    channel: Union[discord.TextChannel, discord.Thread],
):
    if not is_owner(interaction):
        await interaction.response.send_message("Only the bot owner can do this.", ephemeral=True)
        return
    CONFIG["output_channel_id"] = channel.id
    save_json(CONFIG_PATH, CONFIG)
    await interaction.response.send_message(f"Output channel set to {channel.mention}", ephemeral=True)


@bot.tree.command(name="show-config", description="Show current channel settings")
async def show_config(interaction: discord.Interaction):
    if not is_owner(interaction):
        await interaction.response.send_message("Only the bot owner can do this.", ephemeral=True)
        return
    in_ch = await resolve_channel(CONFIG.get("input_channel_id"))
    out_ch = await resolve_channel(CONFIG.get("output_channel_id"))
    await interaction.response.send_message(
        f"Input channel:  {in_ch.mention if in_ch else 'not set'}\n"
        f"Output channel: {out_ch.mention if out_ch else 'not set'}",
        ephemeral=True
    )


def parse_rounds(rounds_str: str):
    try:
        vals = {int(r.strip()) for r in rounds_str.split(",") if r.strip()}
    except ValueError:
        return None
    if not vals.issubset(ALL_ROUNDS):
        return None
    return vals


def user_entry(user_id: str, display_name: str):
    entry = DB.setdefault(user_id, {"player_name": display_name, "submissions": []})
    entry["player_name"] = display_name
    return entry


def covered_rounds(entry: dict) -> set:
    covered = set()
    for sub in entry["submissions"]:
        for r in sub["rounds"]:
            covered.add(int(r))
    return covered


def build_round_map(entry: dict) -> dict:
    """round -> {category -> {field: value}}, merged across submissions."""
    round_map = {}
    for sub in entry["submissions"]:
        for r in sub["rounds"]:
            round_map.setdefault(int(r), {})
            for cat, fields in sub["categories"].items():
                round_map[int(r)].setdefault(cat, {}).update(fields)
    return round_map


def collect_conflicts(round_map: dict) -> dict:
    """Return {round: {field: {category: value}}} for fields that differ across categories."""
    conflicts = {}
    for r, cats in round_map.items():
        field_sources = {}
        for cat, fields in cats.items():
            for k, v in fields.items():
                if v == "":
                    continue
                field_sources.setdefault(k, {})[cat] = v

        round_conflicts = {}
        for k, sources in field_sources.items():
            if len(sources) > 1:
                normalized = {v.strip().lower() for v in sources.values()}
                if len(normalized) > 1:
                    round_conflicts[k] = sources

        if round_conflicts:
            conflicts[r] = round_conflicts
    return conflicts


def build_wide_csv(entry: dict, round_map: dict) -> str:
    per_round_fields = {}
    for r in sorted(round_map.keys()):
        merged = {}
        for cat, fields in round_map[r].items():
            for k, v in fields.items():
                if k not in merged or merged[k] == "":
                    merged[k] = v
        per_round_fields[r] = merged

    all_fields = []
    seen = set()
    for r in sorted(per_round_fields.keys()):
        for k in per_round_fields[r].keys():
            if k not in seen:
                seen.add(k)
                all_fields.append(k)

    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=",", quoting=csv.QUOTE_MINIMAL)

    writer.writerow([entry["player_name"], "", "", "", ""])
    writer.writerow(["", "R1", "R2", "R3", "R4"])

    for field in all_fields:
        row = [field]
        for r in [1, 2, 3, 4]:
            row.append(per_round_fields.get(r, {}).get(field, ""))
        writer.writerow(row)

    return buf.getvalue().strip()


def build_long_csv(entry: dict, round_map: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=",", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["player_name", "round", "category", "field", "value"])
    for r in sorted(round_map.keys()):
        for cat, fields in round_map[r].items():
            for k, v in fields.items():
                writer.writerow([entry["player_name"], r, cat, k, v])
    return buf.getvalue().strip()


async def send_csv_result(target, entry, round_map):
    conflicts = collect_conflicts(round_map)

    wide = build_wide_csv(entry, round_map)
    if len(wide) + 20 <= 1900:
        await target.send(f"```csv\n{wide}\n```")
    else:
        long_csv = build_long_csv(entry, round_map)
        if len(long_csv) + 20 <= 1900:
            await target.send(f"```csv\n{long_csv}\n```")
        else:
            payload = long_csv.encode("utf-8")
            f = discord.File(io.BytesIO(payload), filename=f"{entry['player_name']}_clash.csv")
            await target.send(f"**{entry['player_name']}** — all 4 rounds covered", file=f)

    if conflicts:
        lines = [f"**Conflicts for {entry['player_name']}** (field read differently across tabs)"]
        for r in sorted(conflicts.keys()):
            lines.append(f"\nRound {r}:")
            for field, sources in conflicts[r].items():
                parts = ", ".join(f"{cat}={val!r}" for cat, val in sources.items())
                lines.append(f"  {field}: {parts}")
        await target.send("\n".join(lines))

    return conflicts


async def fetch_last_user_images(channel, user_id, max_scan=5):
    async for msg in channel.history(limit=max_scan):
        if msg.author.id != user_id:
            continue
        imgs = [a for a in msg.attachments if a.filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))]
        if imgs:
            return imgs
    return []


@bot.tree.command(name="clash", description="Submit a character for specific rounds")
@app_commands.describe(rounds="Rounds you're using this character for, e.g. 1,3,4")
async def clash(interaction: discord.Interaction, rounds: str):
    if not is_owner(interaction):
        await interaction.response.send_message("Only the bot owner can do this.", ephemeral=True)
        return

    in_id = CONFIG.get("input_channel_id")
    if in_id:
        ch = interaction.channel
        in_thread = isinstance(ch, discord.Thread) and ch.parent_id == in_id
        if ch.id != in_id and not in_thread:
            await interaction.response.send_message(
                f"Please use this command in <#{in_id}> or its threads.", ephemeral=True
            )
            return

    await interaction.response.defer(ephemeral=True)

    parsed = parse_rounds(rounds)
    if parsed is None:
        await interaction.followup.send("Invalid rounds. Use values from 1 to 4, e.g. `1,3,4`.", ephemeral=True)
        return

    attachments = []
    attachments = await fetch_last_user_images(interaction.channel, interaction.user.id)
    if not attachments:
        await interaction.followup.send(
            "No recent message with images found. Upload screenshots first, then run this command.",
            ephemeral=True
        )
        return

    user_id = str(interaction.user.id)
    entry = user_entry(user_id, interaction.user.display_name)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_author = "".join(c for c in interaction.user.name if c.isalnum() or c in "-_") or "user"

    saved_paths = []
    for idx, att in enumerate(attachments):
        if not att.filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            continue
        safe_name = "".join(c for c in att.filename if c.isalnum() or c in "-_.")
        out_path = SAVE_DIR / f"{timestamp}_{safe_author}_{idx}_{safe_name}"
        try:
            out_path.write_bytes(await att.read())
            saved_paths.append(out_path)
        except Exception as e:
            await interaction.followup.send(f"Failed to save {att.filename}: {e}", ephemeral=True)

    if not saved_paths:
        await interaction.followup.send("No valid image attachments found.", ephemeral=True)
        return

    submission = {
        "rounds": sorted(parsed),
        "image": str(saved_paths[0]),
        "categories": {},
    }

    used_categories = []
    for img_path in saved_paths:
        p = PlayerData(player_name=interaction.user.display_name, rounds=sorted(parsed))
        try:
            process_image(img_path, p, rec_model)
            for cat, fields in p.categories.items():
                if cat in ANCHOR_ROIS and ANCHOR_ROIS[cat]["offsets"]:
                    submission["categories"].setdefault(cat, {}).update(fields)
                    used_categories.append(cat)
        except Exception as e:
            print(f"[{img_path.name}] processing failed: {e}")

    if not used_categories:
        await interaction.followup.send(
            "None of the uploaded images could be classified. Check the screenshots and try again.",
            ephemeral=True
        )
        return

    found = set(submission["categories"].keys())
    missing_cats = sorted(REQUIRED_CATEGORIES - found)
    missing_cat_str = f" Missing tabs: {', '.join(missing_cats)}." if missing_cats else ""

    entry["submissions"].append(submission)
    save_json(DB_PATH, DB)

    summary = format_submission_summary(submission["categories"], parsed)

    covered = covered_rounds(entry)
    missing_rounds = sorted(ALL_ROUNDS - covered)

    if missing_rounds:
        missing_rounds_str = ", ".join(str(m) for m in missing_rounds)
        await interaction.followup.send(
            f"{summary}\n\n"
            f"Recorded rounds {sorted(parsed)} ({', '.join(used_categories)})."
            f"{missing_cat_str} Still missing rounds: {missing_rounds_str}.",
            ephemeral=True
        )
        return

    out_id = CONFIG.get("output_channel_id")
    target = await resolve_channel(out_id) if out_id else interaction.channel
    if target is None:
        await interaction.followup.send("Output channel not found. Check /output-channel.", ephemeral=True)
        return

    round_map = build_round_map(entry)
    conflicts = await send_csv_result(target, entry, round_map)

    if conflicts:
        await interaction.followup.send(
            f"{summary}\n\n"
            f"All 4 rounds covered. CSV posted to {target.mention}. "
            f"Conflicts detected in rounds {sorted(conflicts.keys())}",
            ephemeral=True
        )
    else:
        await interaction.followup.send(
            f"{summary}\n\n"
            f"All 4 rounds covered. CSV posted with no conflicts.",
            ephemeral=True
        )


@bot.tree.command(name="clash-participants", description="Show how many players have filled out rounds")
async def clash_participants(interaction: discord.Interaction):
    if not is_owner(interaction):
        await interaction.response.send_message("Only the bot owner can do this.", ephemeral=True)
        return

    total = len(DB)
    complete = 0
    incomplete = 0
    lines = []
    for uid, entry in DB.items():
        covered = covered_rounds(entry)
        if covered == ALL_ROUNDS:
            complete += 1
            status = "complete"
        else:
            incomplete += 1
            missing = sorted(ALL_ROUNDS - covered)
            status = f"missing {missing}"
        lines.append(f"- {entry['player_name']}: {status}")

    summary = f"Participants: {total} (complete: {complete}, incomplete: {incomplete})"
    detail = "\n".join(lines) if lines else "No participants yet."
    await interaction.response.send_message(f"{summary}\n{detail}", ephemeral=True)


@bot.tree.command(name="reset-db", description="Archive the clash database and start fresh")
async def reset_db(interaction: discord.Interaction):
    if not is_owner(interaction):
        await interaction.response.send_message("Only the bot owner can do this.", ephemeral=True)
        return

    archive_dir = Path("./archive")
    archive_dir.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = archive_dir / f"clash_db_{timestamp}.json"
        shutil.copy2(DB_PATH, archive_path)
    else:
        archive_path = None

    DB.clear()
    save_json(DB_PATH, DB)

    if archive_path is not None:
        await interaction.response.send_message(
            f"Clash database archived to `{archive_path.name}` and cleared.",
            ephemeral=True
        )
    else:
        await interaction.response.send_message("No existing database file to archive. Database cleared.", ephemeral=True)



@bot.event
async def on_message(message):
    await bot.process_commands(message)


if __name__ == "__main__":
    bot.run(TOKEN)

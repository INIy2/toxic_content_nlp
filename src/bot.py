import asyncio
import html
import io
import os

import aiohttp
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

load_dotenv()
SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:8000")
DEMO = os.getenv("DEMO_LIMITS") == "1"

MARKS = {
    0: "🟢 0, нейтральное",
    1: "🟠 1, оскорбительное",
    2: "🔴 2, токсичное",
}

dp = Dispatcher()


@dp.message(CommandStart())
async def start(message: Message):
    await message.answer("Запиши гс, я отправлю ответ")


def render(result):
    if result["label"] == -1:
        return "Не разобрал речь 🤷"
    probs = result["probs"]
    lines = [
        MARKS[result["label"]],
        f"<i>{html.escape(result['text'][:1700])}</i>",
        f"🟢 {probs['neutral']:.0%}   🟠 {probs['insult']:.0%}   🔴 {probs['toxic']:.0%}",
    ]
    if result["doubtful"]:
        lines.append("🤔 не уверен, лучше проверить вручную")
    return "\n".join(lines)


async def ask_server(path, **kwargs):
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(SERVER_URL + path, **kwargs) as resp:
            if resp.status != 200:
                raise RuntimeError(await resp.text())
            return await resp.json()


@dp.message(F.voice | F.audio | F.video_note | F.document)
async def on_audio(message: Message, bot: Bot):
    media = message.voice or message.audio or message.video_note or message.document
    if DEMO and (not message.voice or media.duration > 30 or (media.file_size or 0) > 2_000_000):
        await message.answer("Запиши гс до 30 секунд и до 2 МБ")
        return
    status = await message.answer("Слушаю...")
    try:
        buf = io.BytesIO()
        await bot.download(media, destination=buf)
        form = aiohttp.FormData()
        form.add_field("file", buf.getvalue(), filename=getattr(media, "file_name", None) or "voice.ogg")
        result = await ask_server("/predict/audio", data=form)
        await status.edit_text(render(result))
    except Exception:
        await status.edit_text("Сервер не отвечает 😕")


@dp.message(F.text)
async def on_text(message: Message):
    try:
        result = await ask_server("/predict/text", json={"text": message.text})
        await message.answer(render(result))
    except Exception:
        await message.answer("Сервер не отвечает 😕")


async def main():
    bot = Bot(os.environ["BOT_TOKEN"], default=DefaultBotProperties(parse_mode="HTML"))
    await dp.start_polling(bot, tasks_concurrency_limit=5 if DEMO else None)


if __name__ == "__main__":
    asyncio.run(main())

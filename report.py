import json
from pathlib import Path
from statistics import median


def table(header, rows):
    def line(values):
        return "| " + " | ".join(str(x) for x in values) + " |"
    return "\n".join([line(header.split()), line(["---"]*len(header.split())), *map(line, rows)])


def quality(items):
    return table("Модель N Фрод Проверки TP FN FP Расходы₽ Brier", [
        (k, m["n"], m["positives"], m["reviews"], m["tp"], m["fn"], m["fp"],
         m["cost"], round(m["brier"], 7)) for k, m in items.items()])


def render(folder):
    data = json.loads((folder / "results.json").read_text())
    journal = json.loads((folder / "incident.json").read_text())
    speed = data["speed"]
    winner = data["winner"]
    test = data["test"][winner]
    update = data["update"]
    drift = data["monitor"]["drift"]
    online = data["online"]
    text = [
        "# Антифрод | результаты эксперимента",
        f"SHA-256 исходников и настроек `{data['source']}`. За месяц поступает {data['size']} заказов.",
        "## Время и задержка меток",
        f"Свободный член генератора {data['bias']:.8f}. Средняя вероятность на зрелом train {data['expected']:.6%}.",
        table("Период С_дня До_дня Срез_меток Взято Исключено Фрод", [
            (k, *s.values()) for k, s in data["splits"].items()]),
        "## Выбор на validation", quality(data["validation"]),
        f"Минимум расходов у **{winner}**. Порог {data['validation'][winner]['threshold']:.8f}.",
        "## Закрытый тест", quality(data["test"]),
        table("Сравнение Δ₽ Нижняя_95% Верхняя_95%", [
            (winner+" − "+k, v["delta"], *v["ci95"]) for k, v in data["bootstrap"].items()]),
        "Парный bootstrap по дням. Отрицательная разность означает экономию при зафиксированных решениях.",
        "## Срезы итоговой модели", quality(test["slices"]),
        table("Модель Brier_до Brier_после", [
            (k, round(m["uncalibrated_brier"], 8), round(m["brier"], 8)) for k, m in data["test"].items()]),
        "### Калибровка итоговой модели",
        table("От N Прогноз Частота", [(b["lower"], b["n"], round(b["predicted"], 6),
                                      round(b["actual"], 6)) for b in test["bins"]]),
        "## Задержка в миллисекундах", ", ".join(speed["host"]),
        table("Режим JSON_байт Пик_KiB Модель_p50 Модель_p95 HTTP_p50 HTTP_p95 Серия_p50 Серия_p95", [
            (name, s["bytes"], round(median(s["peaks"])/1024, 1),
             *(round(s[k][p], 6) for k in ("model", "http", "burst") for p in ("median", "p95")))
            for name, s in speed.items() if name != "host"]),
        f"На тесте совпали все {data['parity']['identical']} вероятностей и решений. "
        f"Стоимость без кеша и с ним составила {data['parity']['plain_cost']} и {data['parity']['cached_cost']} ₽.",
        "## Повторное воспроизведение", quality({"replay": data["replay"]}),
        f"Через обработчик прошло {online['n']} заказов. Ошибок {online['errors']}, переполнений {online['overflow']}.",
        "## Инцидент", table("Конец_минуты N Ошибки Доля p95_мс", [
            (w["end_minute"], w["n"], w["errors"], round(w["rate"], 5), w["p95"]) for w in journal["windows"]]),
        f"После отката к {journal['transitions'][-1]['active']['version']} успешно прошли "
        f"{journal['transitions'][-1]['n']} запросов.",
        f"Доля новых аккаунтов выросла с {drift['reference']:.2%} до {drift['new_share']:.2%} "
        f"на {drift['n']} запросах. Действие `{drift['action']}`.",
        table("День Готовность N FN FP Расходы₽", [
            (r["day"], format(r["coverage"], ".2%"), r["quality"]["n"], r["quality"]["fn"],
             r["quality"]["fp"], r["quality"]["cost"]) for r in data["monitor"]["delayed"]]),
        "## Допуск после переобучения", quality({k: update[k] for k in ("control", "candidate")}),
        f"Кандидат запросил {update['candidate']['requested']} проверок. "
        f"95% ДИ разности расходов в рублях {update['bootstrap']['ci95']}. "
        f"Решение о замене — {update['accepted']}. Активна версия **{update['active']}**.",
        "[Сводка и контрольные суммы](results.json) · [Журнал](incident.json) · [Замеры](timings.csv)"
    ]
    (folder / "report.md").write_text("\n\n".join(text) + "\n", encoding="utf8")


if __name__ == "__main__":
    render(Path("."))

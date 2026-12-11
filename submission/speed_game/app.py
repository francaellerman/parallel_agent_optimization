"""The long-output game's synthetic trace: three coding agents build a small habit-tracker app.

Same turn format as agents.py, plus long `write` steps (a file or a draft): each turn writes
about 3,000 tokens, so speed matters. At 144 tok/s a turn takes ~25 s, at 35 tok/s ~1.5 min.
Chains are uneven:

  backend   5 turns: data model, API, streak logic, tests, then merge
  frontend  2 turns: the screens, then merge
  qa_docs   2 turns: end-to-end tests and README, then publish

The human only answers short design questions; the code itself is not shown.
"""

from __future__ import annotations

from .agents import think, tool, write

AGENTS = [
    {"id": "backend", "name": "Backend", "turns": [
        {"steps": [
            think("Starting the backend for a habit tracker. The data model comes first: habits, check-ins, users."),
            tool('repo.search("existing models")', 2.0, "Empty repo apart from a project template."),
            write("models.py and the first database migration", 3000),
            think("One open choice changes the model: how flexible a habit's schedule is."),
        ], "message": "Data model drafted: users, habits and daily check-ins. Schedules are the open question: daily "
                      "only is simple; custom schedules (like 3 times a week) need more logic everywhere.",
           "question": "Daily habits only, or custom schedules too?"},
        {"steps": [
            think("Their schedule answer is in the model now. Next: the API endpoints and sign-in."),
            write("api/habits.py and api/checkins.py with request validation", 3800),
            tool('run("pytest -q api")', 4.0, "18 passed."),
            think("Sign-in is the next real decision; it affects the API and the frontend."),
        ], "message": "API written and passing its first tests: create and edit habits, check in, list history. "
                      "Next is sign-in: email magic links need no passwords; Google and Apple are one tap but add setup.",
           "question": "Sign in with email links, or Google/Apple accounts?"},
        {"steps": [
            think("Now the core logic people care about: streaks and reminders."),
            write("streaks.py and the daily reminder job", 3400),
            tool('run("pytest -q streaks")', 3.5, "11 passed."),
            think("Missed days are a product decision, not a technical one. Ask."),
        ], "message": "Streaks and reminders are working. When someone misses a day, the streak can reset to zero, "
                      "or they can use one 'freeze' a week to keep it.",
           "question": "Reset streaks on a missed day, or allow one freeze a week?"},
        {"steps": [
            think("Harden it: tests for edge cases (time zones, daylight saving) and data retention."),
            write("tests for time zones and retention, plus the retention job", 4000),
            tool('run("pytest -q")', 5.0, "64 passed."),
        ], "message": "Edge cases covered, including time zones and daylight saving. Last decision: what happens to "
                      "accounts nobody has used in a long time.",
           "question": "Keep data forever, or delete accounts after a year of inactivity?"},
        {"steps": [
            think("All decisions are in. Write the pull request summary."),
            write("the pull request description", 1500),
            tool('ci.run()', 4.0, "All checks green."),
        ], "message": "Backend pull request ready: models, API, streaks, reminders, retention. 64 tests, CI green.",
           "question": "Merge the backend?"},
    ]},
    {"id": "frontend", "name": "Frontend", "turns": [
        {"steps": [
            think("Building the app screens: home, habit editor, history. The home screen is the main choice."),
            tool('design.search("habit tracker home screen patterns")', 3.0,
                 "Two common patterns: today's checklist, or a calendar heatmap of past days."),
            write("the home, editor and history screens with their styles", 4400),
            tool('run("npm test")', 4.0, "Component tests pass."),
        ], "message": "Screens built: home, habit editor and history. The home screen can open on today's checklist "
                      "(fast to tick off) or a calendar heatmap (shows progress at a glance).",
           "question": "Home screen: today's checklist, or the calendar heatmap?"},
        {"steps": [
            think("Apply their choice to the home screen and write the pull request."),
            write("the updated home screen and the pull request description", 1600),
            tool('ci.run()', 4.0, "All checks green."),
        ], "message": "Frontend pull request ready, with your home screen choice. CI green.",
           "question": "Merge the frontend?"},
    ]},
    {"id": "qa_docs", "name": "QA & docs", "turns": [
        {"steps": [
            think("Writing end-to-end tests that click through the app, and the README."),
            write("end-to-end tests and a first README draft", 3600),
            tool('run("playwright test")', 5.0, "9 passed."),
            think("The README reads very differently depending on who it's for."),
        ], "message": "End-to-end tests pass (sign up, add a habit, check in, view history). The README can be written "
                      "for people installing the app, or for developers who want to contribute.",
           "question": "Who is the README for: users or contributors?"},
        {"steps": [
            think("Rewrite the README for that audience and publish the docs site."),
            write("the final README and the docs pages", 1200),
        ], "message": "README rewritten for your audience and the docs site is ready to publish.",
           "question": "Publish the docs?"},
    ]},
]

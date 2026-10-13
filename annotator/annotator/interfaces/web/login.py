"""Login pacing: why guessing a passcode takes forever, and how the two logins share that.

A passcode is a short secret, and the server is on a home network, so the one defence against someone
who tries passcodes one after the other is to make each try slow. That is all this module does. The
attempts at logging in take turns. The first is looked at at once and each one after it
``WRONG_PASSCODE_DELAY`` (a second) after the one before, however many connections they come from, and
a wrong passcode is answered (401) only after one more delay. So at most one passcode is tried a second:
a six-digit one takes days to find.

The waiting is done *before* the passcode is looked at, not only when it turns out to be wrong;
otherwise a program that sends a thousand guesses together would have the right one answered at once, and
nothing would be slowed down. A right passcode with nobody in line is answered at once, so a person who
types the passcode correctly never waits. At most ``MAX_PENDING_LOGINS`` attempts wait in line; one more is
refused (429) without being looked at, so that a flood cannot make the server hold an ever longer line of
waiting requests.

**One line for both logins.** The expert's login (``POST /api/login``) and the admin's
(``POST /api/admin/login``) take their turns in the same line, because they share one place to keep it,
``app.state.next_login_turn`` (the time at which the next attempt may be looked at). The admin's passcode
guards more than the expert's, and if each door had a line of its own a program could try a passcode a
second at each, and would try the admin's as fast as the expert's. Shared, the two doors together let
through one attempt a second.

(The code is written once, in ``check_passcode``, which both routes call. The routes themselves, and
what they do after a right passcode, are in ``app.py``.)
"""

import asyncio
import hmac
import math
import time

from annotator.interfaces.web.errors import ApiError

# The seconds between two login attempts (each waits for its turn, which comes this long after the
# turn of the one before), and the seconds a wrong passcode is made to wait before it is answered.
# A person who mistyped does not mind; a program that tries passcodes is held to one a second.
WRONG_PASSCODE_DELAY = 1.0

# How many login attempts may wait in line for their turn. Past that, an attempt is refused (429).
# Nobody typing a passcode on an iPad gets near it.
MAX_PENDING_LOGINS = 10


def clock() -> float:
    """The time that paces the login attempts, in seconds.

    A monotonic clock: it only goes forward, whatever happens to the computer's own time (set
    right by the network, say), which could otherwise let a whole line of attempts through at
    once. It is a function so that a test can replace it.
    """
    return time.monotonic()


def book_a_turn(state, now: float) -> float | None:
    """Take the next place in the line of login attempts: how long to wait for it, or ``None``.

    The attempts take turns. The first is looked at at once (the wait is 0) and each one after
    it ``WRONG_PASSCODE_DELAY`` seconds after the one before, so passcodes are tried at most
    once per delay, whatever the number of connections. ``state.next_login_turn`` is the time
    of the next free place. Nothing here waits or awaits, so no other request can come between
    the reading of it and the writing of it.

    The wait comes *before* the passcode is looked at. If the passcode were looked at at once
    and only the wrong ones were held back, a program that sends a thousand guesses together
    would have the right one answered the moment it arrived, and the delay would slow it down
    by nothing. Held to their turns, the guesses are looked at one by one. Every attempt takes
    a turn, since nobody can tell a right passcode from a wrong one before looking at it; so a
    right passcode waits too when others are in line, and with nobody in line it does not.

    At most ``MAX_PENDING_LOGINS`` attempts wait for their turn, behind the one that is being
    looked at. If the line is longer than that, ``None`` is returned and nothing is booked: the
    attempt is turned away without being looked at, and a flood of attempts cannot make the
    server keep an ever growing line of waiting requests.
    """
    turn = max(now, state.next_login_turn)
    # (the 1e-9 keeps the sum of many delays, which floating point numbers cannot add exactly,
    # from turning the last place of the line into a refusal)
    if turn - now > MAX_PENDING_LOGINS * WRONG_PASSCODE_DELAY + 1e-9:
        return None
    state.next_login_turn = turn + WRONG_PASSCODE_DELAY
    return turn - now


async def check_passcode(state, given: str, expected: str) -> None:
    """Wait for this attempt's turn, then check the passcode; return if it is right, raise if not.

    ``state`` is where the line is kept (``app.state``), ``given`` what was typed and ``expected`` the
    passcode of the login that is being tried (the expert's or the admin's). The attempt books its
    turn (``book_a_turn``); if the line is full it is refused at once with 429 ``too_many_attempts``, whatever
    the passcode, and ``retry_after`` says in seconds when to come back. Otherwise it waits for its turn
    and the passcode is checked: a wrong one is answered with 401 ``wrong_passcode`` after one more delay.

    The route is ``async`` so that the waiting does not hold up other requests: ``asyncio.sleep`` gives
    the thread back while it waits. ``given`` is trimmed (a keyboard may add a space after a word it has
    completed); ``expected`` is compared as it is. ``compare_digest`` takes the same time for any wrong
    passcode: ``==`` stops at the first letter that differs, and the time it took could be used to find the
    passcode a letter at a time.
    """
    wait = book_a_turn(state, clock())
    if wait is None:
        raise ApiError(429, "too_many_attempts",
                       "too many login attempts at the same time; wait a moment and try again",
                       retry_after=max(1, math.ceil(WRONG_PASSCODE_DELAY)))
    if wait > 0:
        await asyncio.sleep(wait)
    if not hmac.compare_digest(given.strip().encode("utf-8"), expected.encode("utf-8")):
        await asyncio.sleep(WRONG_PASSCODE_DELAY)
        raise ApiError(401, "wrong_passcode", "the passcode is wrong")

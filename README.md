# Greeter

A simulated robot arm that notices people with a webcam, turns to them, says hello, and moves on.

| Nobody in view: slow idle scan | Someone across the room: turn and greet | Up close |
| --- | --- | --- |
| ![The simulated arm turned to one side with an empty room in the camera view](docs/1-idle-scan.jpg) | ![The arm facing a person standing in the camera view](docs/2-person-across-room.jpg) | ![The arm facing a person sitting close to the camera](docs/3-person-close.jpg) |

Each still shows the Viam 3D scene, Greeter's log, and my laptop camera. The full 74-second run (also in the repo as `demo.mp4`):

https://github.com/user-attachments/assets/101efa48-4799-4ba4-b639-65a9c1f65bc1

## The three questions you asked

**Where does the camera sit?** On the arm's base, facing the aisle, pointing the same way the forearm points at rest. One fixed camera, one turning arm, no calibration step.

**How does a detection become an arm command, and why?** The left-right center of the person's box maps linearly across the camera's field of view (65° by default) to a turn of the base joint. A person at the right edge of the frame is a turn of about 32° to the right. Their height in the frame adds a small wrist tilt, so the arm looks toward faces. Because the camera and arm share an origin, the angle in the image is the angle the base needs, so I didn't need inverse kinematics. It's also easy to explain and to tune live at a booth. Targets are smoothed, and moves under 2° are skipped, so a jittery box doesn't make a jittery arm.

**What would I do differently on a real arm?** Measure the real camera-to-arm offset and use Viam's frame system. Read joint and speed limits from the arm's kinematics, where I used my own conservative numbers. Slow it down, add a safety stop, and never let it reach toward a person. And test with motion that takes time: the builtin `fake` arm jumps instantly, so the SO-101 simulated arm is the first thing I'd try next.

## How it behaves

You know an animal has seen you because it looks at you, wags its tail, and then settles. Greeter goes through the same phases.

| Situation | What Greeter does |
| --- | --- |
| Someone appears | Turns toward the biggest (usually closest) person |
| The arm is facing them | **Waves** three times and holds for 3 seconds |
| Same spot again, 8 seconds later | **Perks up and nods** once. An animal doesn't wag at you twice. |
| Others are waiting | Moves on to someone it hasn't greeted |
| The detection flickers | Holds its gaze for up to a second |
| Nobody for 4 seconds | Slowly scans side to side |

## Run it

Python 3.10 or newer, on a Mac or Linux computer with a webcam.

1. Create a machine at [app.viam.com](https://app.viam.com) and add the resources in `machine_config.json` (`cam`, `arm`, `people_detector`).
2. Start `viam-server`. On my Mac it needed `-disable-mdns` (see Feedback).
3. In a second terminal:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export VIAM_ADDRESS="..." VIAM_API_KEY_ID="..." VIAM_API_KEY="..."   # from the CONNECT tab
python greeter.py        # options: --hold 3 --hfov 65 --flip-pan --duration 60
```

Open the **3D scene** tab and stand a few steps back from the camera. Tests run without a robot: `python -m pytest -q`.

## Not getting stuck

- Every command is clamped to a safe range, so Greeter never asks for a pose the arm can't reach.
- Each move has a 5-second timeout. After three failed moves it returns to rest and pauses.
- The arm moves in the background while the loop keeps watching, so a slow move never blocks it.
- A failed detection counts as "nobody there." The loop keeps running.

The decision logic has no Viam code in it, so all of this is covered by 18 tests.

## Known limitations

- **It remembers places, not people.** Walk to a new spot and it waves again. You can see this in the demo. Tracking identity would fix it.
- **It looks away from someone it just greeted** if nobody else is around, and starts its idle scan.
- **The failure handling has only met a pretend arm.** With the `fake` arm every move succeeds instantly.
- **Two people crossing paths can swap.**

## What I learned

I built this on a university-managed laptop, and I expected setup to be the hard part. It was. I usually code on machines I control, so this was a useful dose of developer empathy: at a company hackathon, half the room is on a locked-down work laptop. Most of my morning went to getting `viam-server` to start, not to the robot.

## How I'd teach this

I picture developers at a hackathon.

1. **Setup first.** Before any robotics, I'd make sure every laptop has Python, a terminal, and wifi that works. Nobody learns anything while their install is failing.
2. **Start with animals.** How do you know a dog has seen you? It looks, it wags, it sits. Those are the robot's phases, and the room now has the design without any jargon.
3. **Take a movement apart.** Any movement has many parts. A wave is turn, arrive, swing, settle. Learning to notice the parts is the real skill here, and it's why the code keeps deciding separate from moving.
4. **When someone is blocked,** I'd pair them with a neighbor, or have them stand with me: they drive, I direct.

## Feedback on Viam

The three I'd act on first. The full list is in [FEEDBACK.md](FEEDBACK.md).

1. **`viam-server` hung on my Mac with no clear error.** The machine stayed on "Awaiting setup" while the log repeated `Waiting for internal resource ... web/$web`. The stack trace on shutdown showed it blocked in the mDNS announcement. `-disable-mdns` fixed it at once. A timeout with a message suggesting that flag would have saved me most of an hour, and it will matter to anyone on a managed laptop.
2. **Nothing appears in the 3D scene until the arm has a frame.** The arm was running but invisible, listed under "Frameless components." A one-click prompt there would help first-timers.
3. **AI coding agents stumble in predictable places.** Mine invented a model file name, used a removed SDK method (`Camera.get_image()`), and could not explain the hang until it had the stack trace. Plainer package file names and error messages would help agents and people alike.

## How I built this

I used Claude as my coding agent. I specified the behavior, reviewed the design, and tested on my own hardware; Claude wrote the implementation and tests from that direction.

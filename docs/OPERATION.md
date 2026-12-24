# Operator guide

OneCam is an aid. It does not replace a safety interlock, a light curtain or a hygiene check.

## Start and stop

1. Double-click `Start_OneCam.bat`. The page opens with the camera off.
2. Press **Start camera**. Wait until "Camera connected" and "Inference online" are green, up to a minute.
3. Keep the page open while you work. It may be in the background or minimised.
4. To pause, press **Stop camera**. To finish, close the tab: the camera, the analysis and the program end within about 15 seconds.
   Refreshing the page does not stop anything.

Pictures are not saved.

## What the page shows

All checks run at the same time; there is nothing to switch.

| Display | Meaning | What to do |
|---|---|---|
| Red **SAFETY ALERT** | a person stands in the zone. It clears one second after the zone is empty | follow the site rule for the zone |
| Amber **NO SAFETY ZONE — NO ALERTS** | no zone is set, so nobody can cause an alert. People, barcodes and hands are still checked | draw a zone, unless the site does not want one |
| **HAND CLEAN** / **HAND DIRTY** | visible dirt on the hands in view. One dirty hand is enough for DIRTY. It says nothing about germs | treat it as a hint and look yourself: small stains are often missed |
| **Decoded** list | values of the Code 128 labels in view | compare with the label if a wrong value would matter |
| **UNREADABLE** | a barcode is there but cannot be read | move it closer, hold it flat and still, avoid reflections |
| Boxes | blue person, green clean hand, red dirty hand, yellow dirt mark, purple barcode | |
| FPS, Latency | 6 to 9 pictures per second and 140 to 200 ms are normal | much lower: see [Troubleshooting](TROUBLESHOOTING.md) |

**While a message such as INFERENCE OFFLINE, WAITING FOR INFERENCE or CAMERA DISCONNECTED is on screen, nothing is being checked and no
alert can appear.** Treat the zone as unsupervised.

## Reading a barcode

Hold one label flat and still, so that the bars fill about a third of the picture width. The value appears after it was read twice,
normally in under half a second. Only Code 128 is read; other codes and QR codes are ignored or shown as UNREADABLE.

## Confidence slider

It sets how sure the system must be before it shows a person or a hand. It does not affect barcodes.

- Something that is not a hand or a person gets a box: move it one step **right**.
- Real people or hands are missed: move it one step **left**.

It starts at 0.70 and returns to that value at the next start. After a change, test the zone by stepping into it.

## Safety zone

1. Press **Edit zone**, or **Draw zone** if there is none. The current zone is shown dashed.
2. Click the corners on the floor, at least three. Right-click removes the last corner, Esc cancels.
3. Press **Save zone**. It replaces the old zone and stays saved after a restart.

**Remove zone** deletes the zone after a question. From then on there are no safety alerts, also after a restart, until a zone is
drawn again; the page says so the whole time. The camera must be on to draw or remove a zone. While you draw, the alert banner is
hidden, so do not rely on it then.

A person counts as inside when the bottom centre of their box, normally the feet, is in the zone. If the feet are hidden or below the
picture, the bottom of the visible body counts, so draw the zone down to the edge of the picture there. Draw it again whenever the
camera was moved, and test it: step in, the alert must appear; step out, it must clear.

## At the start of a shift

1. Both dots are green, the picture shows the usual view, and the zone is drawn in it.
2. Step into the zone and out again.
3. Hold up a known label and compare the value.

If one of these fails, do not rely on OneCam, and call maintenance.

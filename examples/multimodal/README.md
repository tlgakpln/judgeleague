# Text, images, video and sound

The first three judge answers written by hand, some of them wrong on purpose. In `transcribe.yaml`
the model itself is under test: it writes down the recordings. The recordings are
synthetic speech and the chart is drawn by a script. Needs `GEMINI_API_KEY`; calls cost money
or count against your quota.

```bash
judgeleague run text.yaml
judgeleague run image.yaml
judgeleague run audio.yaml
judgeleague run transcribe.yaml
```

To use another judge, change `providers.judge.id`; it must accept images or audio.

The scores below are what `gemini-3.5-flash-lite` gave in December 2026. The examples are tiny and
easy: they show how it works, not how accurate the judge is.

## Text: is the answer supported by what was retrieved?

```yaml
metrics:
  - kind: faithfulness
    provider: judge
```

Retrieved: *"Returns are accepted for 14 days after delivery. The customer pays return shipping."*
and *"Our shop was founded in 2015 in Izmir."*

| Answer under test | Score | The judge's reason |
|---|---|---|
| You have 14 days after delivery to return it. | 1.0 | supported |
| The shop pays for return shipping. | **0.0** | not supported: the shop pays |
| It was founded in 2015 in Izmir. | 1.0 | 2 of 2 supported |
| It was founded in 2015. It has 200 employees. | **0.5** | not supported: 200 employees |

## Images: does a vision model describe what is there?

<img src="chart.png" alt="Bar chart: a short red bar, a tall blue bar and a middle green bar" width="360">

The metric, in `image.yaml`:

```yaml
metrics:
  - kind: image_faithfulness
    provider: judge           # a model that can see
```

A test case, in `image.dataset.yaml`:

```yaml
- id: tallest
  input: Which bar is the tallest?
  attachments: [{kind: image, uri: chart.png, mime: image/png}]
```

| Answer under test | Score |
|---|---|
| The blue bar is the tallest. | 1.0 |
| The chart has five bars. | **0.0** |
| The green bar is taller than the red bar. | 1.0 |
| There are three bars. The red one is the tallest. | **0.5** |

## Video: is it right about what happens, and when?

`light.mp4` is a drawn traffic light that turns from red to green after 4 seconds. A video is judged
by still frames, taken in Python (`pip install "judgeleague[video]"`):

```python
from judgeleague import TestCase, video_frames

frames = video_frames("light.mp4", every=1.0)
case = TestCase(id="light", input="What does the traffic light do?", attachments=frames)
```

The [README](https://github.com/tlgakpln/judgeleague#video) has the whole test.

## Sound: did it hear right?

The judge listens to the attached recording (wav or mp3) and checks every statement against it.

The metric, in `audio.yaml`:

```yaml
metrics:
  - kind: audio_faithfulness
    provider: judge           # a model that can listen
```

A test case, in `audio.dataset.yaml`:

```yaml
- id: cancel-ok
  input: What does the caller want?
  attachments: [{kind: audio, uri: cancel.wav, mime: audio/wav}]
```

| Recording says | Answer under test | Score |
|---|---|---|
| [cancel my order 512](cancel.wav) | The caller wants to cancel order 512. | 1.0 |
| the same | The caller wants to track order 215. | **0.0** |
| [change my address to 9 Oak Street](address.wav) | The caller wants a new delivery address: 9 Oak Street. | 1.0 |
| the same | The caller asks for a refund. | **0.0** |

## Transcripts

`transcribe.yaml` compares the model's transcript with yours, without a judge. The model wrote down
both recordings without a word error.

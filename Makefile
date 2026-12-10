.PHONY: test mock demo-video

test:
	python -m pytest

mock:
	python -m pet_guard --config config.mock.yaml --mock --no-mqtt --no-pace --max-frames 140

demo-video:
	python scripts/make_demo_video.py --output data/demo.avi

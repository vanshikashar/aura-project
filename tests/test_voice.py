# tests/test_voice.py

def test_voice_monitor():
    from detection.voice_detection import VoiceMonitor
    vm = VoiceMonitor()
    assert hasattr(vm, "get_status")

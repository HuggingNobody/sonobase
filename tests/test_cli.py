import numpy as np

from sonobase.cli import main


def test_info_command(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "version" in out
    assert "feature" in out


def test_features_command_writes_npy(tmp_path, capsys):
    out_file = tmp_path / "feats.npy"
    rc = main(["features", "--output", str(out_file), "--n-mels", "32"])
    assert rc == 0
    assert out_file.exists()
    feats = np.load(out_file)
    assert feats.shape[0] == 32


def test_features_reads_wav(tmp_path):
    from sonobase.utils.io import write_wav

    sig = np.zeros(16000, dtype=np.float32)
    wav = tmp_path / "clip.wav"
    write_wav(wav, sig, 16000)
    assert main(["features", "--input", str(wav)]) == 0


def test_mask_demo_command(capsys):
    assert main(["mask-demo", "--strategy", "block", "--mask-ratio", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "mask ratio" in out


def test_no_command_prints_help(capsys):
    assert main([]) == 1

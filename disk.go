package main

const (
	diskMarginBytes = 256 << 20
	maxModelBytes   = 128 << 30
	maxJSONBytes    = 1 << 20
)

var getDiskUsage = diskUsage

func admitBytes(need int64) error {
	_, free, err := getDiskUsage()
	if err != nil {
		return err
	}
	if need < 0 {
		need = 0
	}
	if need > maxModelBytes {
		return errString("file is too large")
	}
	if free < need+diskMarginBytes {
		return errString("not enough disk space")
	}
	return nil
}

type errString string

func (e errString) Error() string { return string(e) }

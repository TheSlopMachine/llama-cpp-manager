package main

import "math"

const (
	diskMarginBytes = 256 << 20
	maxModelBytes   = 128 << 30
	maxJSONBytes    = 1 << 20
)

const (
	errFileTooLarge      = errString("file is too large")
	errInsufficientSpace = errString("not enough disk space")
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
		return errFileTooLarge
	}
	if free < 0 || free < need+diskMarginBytes {
		return errInsufficientSpace
	}
	return nil
}

// streamLimit returns the maximum bytes to read (cap+1 so hitting limit signals overflow)
// and whether the cap comes from free disk space rather than maxModelBytes.
func streamLimit(contentLength int64) (limit int64, diskLimited bool, err error) {
	limit = int64(maxModelBytes) + 1
	if contentLength >= 0 {
		return limit, false, nil
	}
	_, free, diskErr := getDiskUsage()
	if diskErr != nil {
		return 0, false, diskErr
	}
	if free <= diskMarginBytes {
		return 0, true, errInsufficientSpace
	}
	remain := free - diskMarginBytes
	if remain < maxModelBytes {
		return remain + 1, true, nil
	}
	return limit, false, nil
}

func saturateInt64(value uint64) int64 {
	if value > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(value)
}

type errString string

func (e errString) Error() string { return string(e) }

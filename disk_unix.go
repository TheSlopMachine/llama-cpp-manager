//go:build unix

package main

import (
	"fmt"
	"math/bits"
	"syscall"
)

func diskUsage() (used int64, free int64, err error) {
	used = diskUsed()
	var stats syscall.Statfs_t
	if err := syscall.Statfs(modelsRoot(), &stats); err != nil {
		return used, 0, err
	}
	if stats.Bsize <= 0 {
		return used, 0, fmt.Errorf("invalid filesystem block size")
	}
	hi, lo := bits.Mul64(uint64(stats.Bavail), uint64(stats.Bsize))
	if hi != 0 {
		return used, saturateInt64(^uint64(0)), nil
	}
	return used, saturateInt64(lo), nil
}

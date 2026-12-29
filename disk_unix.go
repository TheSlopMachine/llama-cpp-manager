//go:build unix

package main

import "syscall"

func diskUsage() (used int64, free int64, err error) {
	used = diskUsed()
	var stats syscall.Statfs_t
	if err := syscall.Statfs(modelsRoot(), &stats); err != nil {
		return used, 0, err
	}
	free = int64(stats.Bavail) * int64(stats.Bsize)
	return used, free, nil
}

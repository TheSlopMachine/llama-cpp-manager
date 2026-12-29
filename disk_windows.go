//go:build windows

package main

import (
	"syscall"
	"unsafe"
)

func diskUsage() (used int64, free int64, err error) {
	used = diskUsed()
	path, err := syscall.UTF16PtrFromString(modelsRoot())
	if err != nil {
		return used, 0, err
	}
	var freeBytesAvailable, totalNumberOfBytes, totalNumberOfFreeBytes uint64
	kernel32 := syscall.NewLazyDLL("kernel32.dll")
	proc := kernel32.NewProc("GetDiskFreeSpaceExW")
	r1, _, callErr := proc.Call(
		uintptr(unsafe.Pointer(path)),
		uintptr(unsafe.Pointer(&freeBytesAvailable)),
		uintptr(unsafe.Pointer(&totalNumberOfBytes)),
		uintptr(unsafe.Pointer(&totalNumberOfFreeBytes)),
	)
	if r1 == 0 {
		if callErr != nil {
			return used, 0, callErr
		}
		return used, 0, syscall.EINVAL
	}
	return used, saturateInt64(freeBytesAvailable), nil
}

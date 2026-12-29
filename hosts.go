package main

import (
	"fmt"
	"net"
	"net/url"
	"strings"
)

var lookupIP = net.LookupIP

var exactDownloadHosts = map[string]bool{
	"huggingface.co":             true,
	"hf.co":                      true,
	"s3.us-east-1.amazonaws.com": true,
	"s3.eu-west-3.amazonaws.com": true,
}

func hostAllowed(host string, extra []string) bool {
	host = strings.ToLower(strings.TrimSuffix(host, "."))
	if host == "" {
		return false
	}
	if exactDownloadHosts[host] {
		return true
	}
	if strings.HasSuffix(host, ".huggingface.co") || strings.HasSuffix(host, ".hf.co") {
		return true
	}
	for _, allowed := range extra {
		if strings.EqualFold(host, allowed) {
			return true
		}
	}
	return false
}

func isHuggingFaceHost(host string) bool {
	host = strings.ToLower(strings.TrimSuffix(host, "."))
	return host == "huggingface.co" || host == "hf.co" ||
		strings.HasSuffix(host, ".huggingface.co") || strings.HasSuffix(host, ".hf.co")
}

func isPublicIP(ip net.IP) bool {
	if ip == nil {
		return false
	}
	if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() ||
		ip.IsMulticast() || ip.IsUnspecified() {
		return false
	}
	if v4 := ip.To4(); v4 != nil {
		if v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127 {
			return false
		}
		if v4[0] == 0 {
			return false
		}
	}
	return true
}

func checkPublicHost(host string, allowPrivate bool) error {
	if allowPrivate {
		return nil
	}
	ips, err := lookupIP(host)
	if err != nil {
		return fmt.Errorf("resolve download host: %w", err)
	}
	if len(ips) == 0 {
		return fmt.Errorf("download host has no addresses")
	}
	for _, ip := range ips {
		if !isPublicIP(ip) {
			return fmt.Errorf("download host resolved to a private address")
		}
	}
	return nil
}

func checkDownloadURL(raw string, extraHosts []string, allowPrivate bool) (*url.URL, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("invalid download URL")
	}
	if parsed.Scheme != "https" {
		return nil, fmt.Errorf("download URL must use https")
	}
	host := parsed.Hostname()
	if host == "" || !hostAllowed(host, extraHosts) {
		return nil, fmt.Errorf("download host is not allowed")
	}
	if err := checkPublicHost(host, allowPrivate); err != nil {
		return nil, err
	}
	return parsed, nil
}

func filenameFromURL(raw string) (string, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("invalid download URL")
	}
	name := parsed.Path
	if i := strings.LastIndex(name, "/"); i >= 0 {
		name = name[i+1:]
	}
	if name == "" || name == "." || name == ".." {
		return "", fmt.Errorf("invalid file name")
	}
	return name, nil
}

package main

import (
	"fmt"
	"net"
	"net/netip"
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

var nonPublicPrefixes = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"),
	netip.MustParsePrefix("10.0.0.0/8"),
	netip.MustParsePrefix("100.64.0.0/10"),
	netip.MustParsePrefix("127.0.0.0/8"),
	netip.MustParsePrefix("169.254.0.0/16"),
	netip.MustParsePrefix("172.16.0.0/12"),
	netip.MustParsePrefix("192.0.0.0/24"),
	netip.MustParsePrefix("192.0.2.0/24"),
	netip.MustParsePrefix("192.168.0.0/16"),
	netip.MustParsePrefix("198.18.0.0/15"),
	netip.MustParsePrefix("198.51.100.0/24"),
	netip.MustParsePrefix("203.0.113.0/24"),
	netip.MustParsePrefix("224.0.0.0/4"),
	netip.MustParsePrefix("240.0.0.0/4"),
	netip.MustParsePrefix("::/128"),
	netip.MustParsePrefix("::1/128"),
	netip.MustParsePrefix("64:ff9b::/96"),
	netip.MustParsePrefix("64:ff9b:1::/48"),
	netip.MustParsePrefix("100::/64"),
	netip.MustParsePrefix("2001:db8::/32"),
	netip.MustParsePrefix("2002::/16"),
	netip.MustParsePrefix("fc00::/7"),
	netip.MustParsePrefix("fe80::/10"),
	netip.MustParsePrefix("ff00::/8"),
}

func normalizeHost(host string) string {
	host = strings.ToLower(host)
	host = strings.TrimSuffix(host, ".")
	if host == "" || strings.HasPrefix(host, ".") || strings.HasSuffix(host, ".") || strings.Contains(host, "..") {
		return ""
	}
	return host
}

func hostAllowed(host string, extra []string) bool {
	host = normalizeHost(host)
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
		if normalized := normalizeHost(allowed); normalized != "" && normalized == host {
			return true
		}
	}
	return false
}

func isLocalHostname(host string) bool {
	host = normalizeHost(host)
	if host == "" {
		return false
	}
	if host == "localhost" {
		return true
	}
	for _, suffix := range []string{".localhost", ".local", ".internal", ".lan", ".home.arpa"} {
		if strings.HasSuffix(host, suffix) {
			return true
		}
	}
	return false
}

func isHuggingFaceHost(host string) bool {
	host = normalizeHost(host)
	if host == "" {
		return false
	}
	return host == "huggingface.co" || host == "hf.co" ||
		strings.HasSuffix(host, ".huggingface.co") || strings.HasSuffix(host, ".hf.co")
}

func isPublicIP(ip net.IP) bool {
	if ip == nil {
		return false
	}
	addr, ok := netip.AddrFromSlice(ip)
	if !ok {
		return false
	}
	addr = addr.Unmap()
	if !addr.IsGlobalUnicast() || addr.IsPrivate() || addr.Zone() != "" {
		return false
	}
	for _, prefix := range nonPublicPrefixes {
		if prefix.Contains(addr) {
			return false
		}
	}
	return true
}

func resolvePublicIPs(host string) ([]net.IP, error) {
	if literal := net.ParseIP(host); literal != nil {
		if !isPublicIP(literal) {
			return nil, fmt.Errorf("download host resolved to a private address")
		}
		return []net.IP{literal}, nil
	}
	ips, err := lookupIP(host)
	if err != nil {
		return nil, fmt.Errorf("resolve download host: %w", err)
	}
	if len(ips) == 0 {
		return nil, fmt.Errorf("download host has no addresses")
	}
	for _, ip := range ips {
		if !isPublicIP(ip) {
			return nil, fmt.Errorf("download host resolved to a private address")
		}
	}
	return ips, nil
}

func checkPublicHost(host string, allowPrivate bool) error {
	if allowPrivate {
		return nil
	}
	_, err := resolvePublicIPs(host)
	return err
}

func parseAllowedDownloadURLWithPolicy(raw string, policy downloadPolicy) (*url.URL, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("invalid download URL")
	}
	if parsed.Scheme != "https" {
		return nil, fmt.Errorf("download URL must use https")
	}
	if parsed.User != nil {
		return nil, fmt.Errorf("download URL must not include credentials")
	}
	host := normalizeHost(parsed.Hostname())
	if host == "" {
		return nil, fmt.Errorf("download host is not allowed")
	}
	if policy.allowAnyHost {
		if !policy.allowPrivate {
			if literal := net.ParseIP(host); literal != nil {
				if !isPublicIP(literal) {
					return nil, fmt.Errorf("download host resolved to a private address")
				}
			} else if isLocalHostname(host) {
				return nil, fmt.Errorf("download host resolved to a private address")
			}
		}
	} else if !hostAllowed(host, policy.extraHosts) {
		return nil, fmt.Errorf("download host is not allowed")
	}
	if port := parsed.Port(); !policy.allowPrivate && port != "" && port != "443" {
		return nil, fmt.Errorf("download port is not allowed")
	}
	return parsed, nil
}

func parseAllowedDownloadURL(raw string, extraHosts []string, allowPrivate bool) (*url.URL, error) {
	return parseAllowedDownloadURLWithPolicy(raw, downloadPolicy{
		extraHosts:   extraHosts,
		allowPrivate: allowPrivate,
	})
}

func checkDownloadURLWithPolicy(raw string, policy downloadPolicy) (*url.URL, error) {
	parsed, err := parseAllowedDownloadURLWithPolicy(raw, policy)
	if err != nil {
		return nil, err
	}
	if err := checkPublicHost(parsed.Hostname(), policy.allowPrivate); err != nil {
		return nil, err
	}
	return parsed, nil
}

func checkDownloadURL(raw string, extraHosts []string, allowPrivate bool) (*url.URL, error) {
	return checkDownloadURLWithPolicy(raw, downloadPolicy{
		extraHosts:   extraHosts,
		allowPrivate: allowPrivate,
	})
}

func filenameFromURL(raw string) (string, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("invalid download URL")
	}
	name := parsed.EscapedPath()
	if i := strings.LastIndex(name, "/"); i >= 0 {
		name = name[i+1:]
	}
	unescaped, err := url.PathUnescape(name)
	if err != nil {
		return "", fmt.Errorf("invalid file name")
	}
	if unescaped == "" || unescaped == "." || unescaped == ".." || strings.ContainsAny(unescaped, "/\\\x00") {
		return "", fmt.Errorf("invalid file name")
	}
	return unescaped, nil
}

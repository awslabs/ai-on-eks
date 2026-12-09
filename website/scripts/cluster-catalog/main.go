package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"github.com/hashicorp/hcl/v2"
	"github.com/hashicorp/hcl/v2/ext/typeexpr"
	"github.com/hashicorp/hcl/v2/hclsyntax"
	"github.com/zclconf/go-cty/cty"
	"github.com/zclconf/go-cty/cty/convert"
	ctyjson "github.com/zclconf/go-cty/cty/json"
)

const base = "infra/base/terraform"
const suffix = "/terraform/blueprint.tfvars"

// Variable metadata and public literal values only. Never publish sensitive defaults
// or preset assignments, even if a future blueprint sets them in source control.
type variable struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Type        string          `json:"type"`
	Default     json.RawMessage `json:"default,omitempty"`
	Sensitive   bool            `json:"sensitive,omitempty"`
	Required    bool            `json:"required,omitempty"`
	Validation  []string        `json:"validation,omitempty"`
	Source      string          `json:"source"`
	constraint  cty.Type
}

type module struct {
	Name   string `json:"name"`
	Source string `json:"source"`
	File   string `json:"file"`
}

type preset struct {
	Path   string                     `json:"path"`
	Values map[string]json.RawMessage `json:"values"`
}

type catalog struct {
	Revision  string     `json:"revision"`
	Variables []variable `json:"variables"`
	Modules   []module   `json:"modules"`
	Presets   []preset   `json:"presets"`
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: cluster-catalog <repository root>")
		os.Exit(1)
	}
	if err := run(os.Args[1]); err != nil {
		fmt.Fprintf(os.Stderr, "cluster catalog: %v\n", err)
		os.Exit(1)
	}
}

func run(root string) error {
	revision, err := git(root, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	out := catalog{Revision: strings.TrimSpace(string(revision))}
	listing, err := git(root, "ls-files", "-z", "--", "infra")
	if err != nil {
		return err
	}
	tracked := make(map[string]bool)
	var files []string
	for _, file := range bytes.Split(listing, []byte{0}) {
		source := string(file)
		if source == "" || tracked[source] {
			continue
		}
		tracked[source] = true
		if rel, ok := strings.CutPrefix(source, base+"/"); ok && !strings.Contains(rel, "/") && strings.HasSuffix(rel, ".tf") {
			files = append(files, source)
		}
	}
	byName := make(map[string]variable)
	for _, source := range files {
		body, err := readBody(root, source)
		if err != nil {
			return err
		}
		for _, block := range body.Blocks {
			switch block.Type {
			case "variable":
				v, err := readVariable(block, source)
				if err != nil {
					return fmt.Errorf("%s: %w", source, err)
				}
				if _, found := byName[v.Name]; found {
					return fmt.Errorf("duplicate variable %s", v.Name)
				}
				byName[v.Name] = v
				out.Variables = append(out.Variables, v)
			case "module":
				attr := block.Body.Attributes["source"]
				value, err := literal(attr, cty.String)
				if err != nil {
					return fmt.Errorf("%s module %s source: %w", source, block.Labels[0], err)
				}
				var name string
				if err := json.Unmarshal(value, &name); err != nil {
					return err
				}
				out.Modules = append(out.Modules, module{block.Labels[0], name, source})
			}
		}
	}
	if len(out.Variables) == 0 {
		return fmt.Errorf("no Terraform variables found in %s", base)
	}
	sort.Slice(out.Modules, func(i, j int) bool { return out.Modules[i].Name < out.Modules[j].Name })
	out.Presets, err = readPresets(root, tracked, byName)
	if err != nil {
		return err
	}
	if len(out.Presets) == 0 {
		return fmt.Errorf("no compatible blueprint.tfvars presets found in infra")
	}
	return json.NewEncoder(os.Stdout).Encode(out)
}

func git(root string, args ...string) ([]byte, error) {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	cmd.Stderr = os.Stderr
	return cmd.Output()
}

func readBody(root, source string) (*hclsyntax.Body, error) {
	input, err := os.ReadFile(filepath.Join(root, source))
	if err != nil {
		return nil, err
	}
	file, diag := hclsyntax.ParseConfig(input, source, hcl.Pos{Line: 1, Column: 1})
	if diag.HasErrors() {
		return nil, diag
	}
	return file.Body.(*hclsyntax.Body), nil
}

func readVariable(block *hclsyntax.Block, source string) (variable, error) {
	attrs := block.Body.Attributes
	v := variable{Name: block.Labels[0], Type: "any", constraint: cty.DynamicPseudoType, Source: source, Required: attrs["default"] == nil}
	if attr := attrs["type"]; attr != nil {
		typ, diag := typeexpr.TypeConstraint(attr.Expr)
		if diag.HasErrors() {
			return v, diag
		}
		v.constraint = typ
		v.Type = typeexpr.TypeString(typ)
	}
	if err := decodeLiteral(attrs["description"], cty.String, &v.Description); err != nil {
		return v, err
	}
	if err := decodeLiteral(attrs["sensitive"], cty.Bool, &v.Sensitive); err != nil {
		return v, err
	}
	if !v.Sensitive && !v.Required {
		value, err := literal(attrs["default"], v.constraint)
		if err != nil {
			return v, fmt.Errorf("%s default: %w", v.Name, err)
		}
		v.Default = value
	}
	for _, rule := range block.Body.Blocks {
		if rule.Type == "validation" {
			var message string
			if err := decodeLiteral(rule.Body.Attributes["error_message"], cty.String, &message); err != nil {
				return v, err
			}
			v.Validation = append(v.Validation, message)
		}
	}
	return v, nil
}

func decodeLiteral(attr *hclsyntax.Attribute, constraint cty.Type, dest any) error {
	if attr == nil {
		return nil
	}
	data, err := literal(attr, constraint)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, dest)
}

func literal(attr *hclsyntax.Attribute, constraint cty.Type) (json.RawMessage, error) {
	if attr == nil {
		return nil, fmt.Errorf("missing literal value")
	}
	value, diag := attr.Expr.Value(nil)
	if diag.HasErrors() {
		return nil, diag
	}
	if constraint != cty.DynamicPseudoType {
		var err error
		value, err = convert.Convert(value, constraint)
		if err != nil {
			return nil, err
		}
	}
	return ctyjson.Marshal(value, value.Type())
}

func readPresets(root string, tracked map[string]bool, variables map[string]variable) ([]preset, error) {
	// Local generated configurations and custom regional profiles are not public.
	paths := make([]string, 0)
	for source := range tracked {
		if strings.HasSuffix(source, suffix) {
			paths = append(paths, source)
		}
	}
	sort.Strings(paths)
	presets := make([]preset, 0)
	for _, source := range paths {
		stack, ok := strings.CutSuffix(source, suffix)
		if !ok || !tracked[stack+"/install.sh"] {
			continue
		}
		compatible, err := baseOnly(root, stack, tracked)
		if err != nil {
			return nil, err
		}
		if !compatible {
			continue
		}
		body, err := readBody(root, source)
		if err != nil {
			return nil, err
		}
		values := make(map[string]json.RawMessage)
		compatible = len(body.Blocks) == 0
		for name, attr := range body.Attributes {
			v, found := variables[name]
			if !found {
				// Do not advertise configurations with stale or stack-specific inputs.
				compatible = false
				break
			}
			if v.Sensitive {
				continue
			}
			value, err := literal(attr, v.constraint)
			if err != nil {
				return nil, fmt.Errorf("%s input %s: %w", source, name, err)
			}
			values[name] = value
		}
		if compatible {
			presets = append(presets, preset{stack, values})
		}
	}
	return presets, nil
}

// The generated file targets the shared base, not a wrapper that adds its own
// Terraform or manifests (for example the static-nodepool stack).
func baseOnly(root, stack string, tracked map[string]bool) (bool, error) {
	prefix := stack + "/terraform/"
	for file := range tracked {
		if rel, ok := strings.CutPrefix(file, prefix); ok && !strings.Contains(rel, "/") && (strings.HasSuffix(rel, ".tf") || strings.HasSuffix(rel, ".tf.json")) {
			return false, nil
		}
	}
	script, err := os.ReadFile(filepath.Join(root, stack, "install.sh"))
	if err != nil {
		return false, err
	}
	copies := 0
	for _, line := range strings.Split(string(script), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 || fields[0] != "cp" {
			continue
		}
		if len(fields) != 4 || fields[1] != "-r" || !strings.HasSuffix(fields[2], "../base/terraform/*") || fields[3] != "./terraform/_LOCAL" {
			return false, nil
		}
		copies++
	}
	return copies == 1, nil
}

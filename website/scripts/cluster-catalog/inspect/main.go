package main

import (
	"encoding/json"
	"syscall/js"

	"github.com/hashicorp/hcl/v2"
	"github.com/hashicorp/hcl/v2/hclsyntax"
	"github.com/zclconf/go-cty/cty"
	ctyjson "github.com/zclconf/go-cty/cty/json"
)

type span struct {
	Start int `json:"start"`
	End   int `json:"end"`
}

type entry struct {
	Name    string          `json:"name"`
	Value   json.RawMessage `json:"value,omitempty"`
	Span    span            `json:"span"`
	Object  bool            `json:"object,omitempty"`
	Members []entry         `json:"members,omitempty"`
}

type result struct {
	Entries []entry `json:"entries,omitempty"`
	Error   string  `json:"error,omitempty"`
}

func inspect(source string) result {
	file, diags := hclsyntax.ParseConfig([]byte(source), "blueprint.tfvars", hcl.InitialPos)
	if diags.HasErrors() {
		return result{Error: diags.Error()}
	}
	body := file.Body.(*hclsyntax.Body)
	if len(body.Blocks) != 0 {
		return result{Error: "Expected variable assignments, not Terraform blocks."}
	}
	entries := make([]entry, 0, len(body.Attributes))
	for name, attr := range body.Attributes {
		item := expression(name, attr.Expr)
		if object, ok := attr.Expr.(*hclsyntax.ObjectConsExpr); ok && name == "enable_cluster_addons" {
			item.Object = true
			seen := make(map[string]bool)
			for _, member := range object.Items {
				key, diag := member.KeyExpr.Value(nil)
				if diag.HasErrors() || key.Type() != cty.String || key.IsNull() || seen[key.AsString()] {
					item.Object = false
					break
				}
				seen[key.AsString()] = true
				item.Members = append(item.Members, expression(key.AsString(), member.ValueExpr))
			}
		}
		entries = append(entries, item)
	}
	return result{Entries: entries}
}

func inspectDefaults(source string) result {
	file, diags := hclsyntax.ParseConfig([]byte(source), "variables.tf", hcl.InitialPos)
	if diags.HasErrors() {
		return result{Error: diags.Error()}
	}
	entries := []entry{}
	for _, block := range file.Body.(*hclsyntax.Body).Blocks {
		if block.Type == "variable" && len(block.Labels) == 1 {
			if attr := block.Body.Attributes["default"]; attr != nil {
				entries = append(entries, expression(block.Labels[0], attr.Expr))
			}
		}
	}
	return result{Entries: entries}
}

func expression(name string, expr hclsyntax.Expression) entry {
	r := expr.Range()
	item := entry{Name: name, Span: span{r.Start.Byte, r.End.Byte}}
	value, diags := expr.Value(nil)
	if !diags.HasErrors() && value.IsWhollyKnown() {
		item.Value, _ = ctyjson.Marshal(value, value.Type())
	}
	return item
}

func main() {
	js.Global().Set("inspectAiOnEksTfvars", js.FuncOf(func(_ js.Value, args []js.Value) any {
		parse := inspect
		if args[1].Bool() {
			parse = inspectDefaults
		}
		data, err := json.Marshal(parse(args[0].String()))
		if err != nil {
			return `{"error":"Could not serialize the parsed file."}`
		}
		return string(data)
	}))
	select {}
}

// Copyright © 2020 wego authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package clock provides a simple stop-watch for measuring elapsed wall-clock time.
package clock

import (
	"time"
)

// Clock records a start time so that callers can query how long has elapsed
// since construction.
type Clock struct {
	start, last time.Time
}

// New creates a Clock whose start and current times are set to now.
func New() *Clock {
	n := time.Now()
	return &Clock{
		start: n,
		last:  n,
	}
}

// AllElapsed returns the total wall-clock duration since the clock was created.
func (c *Clock) AllElapsed() time.Duration {
	return time.Now().Sub(c.start)
}

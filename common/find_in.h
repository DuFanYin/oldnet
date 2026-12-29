// An entry of a map by its key, or null: what is asked of a map that may not have it.
#pragma once

namespace common {

template <class Map, class Key> auto *find_in(Map &map, const Key &key)
{
	const auto entry = map.find(key);
	return entry == map.end() ? nullptr : &entry->second;
}

}  // namespace common

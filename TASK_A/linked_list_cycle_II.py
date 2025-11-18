# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, x):
#         self.val = x
#         self.next = None

class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        
        # Edge case: empty list or single node → no cycle
        if not head or not head.next:
            return None
        
        slow = head
        fast = head
        
        # Detect cycle if it exists
        while fast and fast.next:
            slow = slow.next          # slow moves 1 step
            fast = fast.next.next     # fast moves 2 steps
            
            if slow == fast:          # pointers meet → cycle detected
                break
        else:
            # If the loop ended normally (no break), no cycle exists
            return None
        
        # 2. Find the start of the cycle
        # Move one pointer to the head
        # Now move both slow and fast one step at a time
        # The point they meet is the cycle's start
        slow = head
        while slow != fast:
            slow = slow.next
            fast = fast.next
        
        # slow (or fast) is now at the cycle start node
        return slow

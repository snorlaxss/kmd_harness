"""Offline replay of the Marvin home progress topic (ROS environment required)."""
import unittest
from unittest.mock import Mock
from MarvinDocker.robotaction.watchers import TaskProgressWatcher
from std_msgs.msg import Float32


class HomeProgressTest(unittest.TestCase):
    def test_completion_survives_queue_reset_until_next_command(self):
        watcher = TaskProgressWatcher(Mock(), "/control/task_percentage")
        watcher.reset()
        for value in (1.0, 0.0, 0.4, 0.97, 0.0):
            watcher._cb(Float32(data=value))
            self.assertFalse(watcher.cycle_completed())
        for value in (0.5, 1.0, 0.0):
            watcher._cb(Float32(data=value))
        self.assertTrue(watcher.cycle_completed())
        watcher.reset()
        watcher._cb(Float32(data=1.0))
        self.assertFalse(watcher.cycle_completed())
